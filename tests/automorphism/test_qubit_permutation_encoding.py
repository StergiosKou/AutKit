"""`search_encoding="qubit_permutation"`: the group of qubit permutations `p` whose `p ⊕ p` preserves the `[X|Z]`
rowspace of a stabilizer code.

The route searches the two-block support graph with each qubit's X and Z columns joined, as `two_block` does, and
the Z columns in a colour of their own, so no automorphism exchanges a qubit's X and Z. Brute force over every qubit
permutation checks the group on small codes, CSS codes check it against the embedded CSS permutation group, and every
group must lie in the two-block group of the same code.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import (
    CODE_422,
    _five_qubit_code,
    _gf2_rank,
    _split_symp,
    css_rows,
    matrix_text,
    pauli_rows,
    permutation_group_elements,
    repo_code,
    steane,
)

import autkit
from autkit import find_code_automorphisms
from autkit.automorphism.graph_automorphism_backends import _perm_group_order_from_generators

GRAPH_BACKENDS = ("traces", "nauty")


def _graph_state(n: int, edges: list[tuple[int, int]]) -> np.ndarray:
    """`[X|Z]` stabilizers `X_v Z_N(v)` of a graph state: its qubit-permutation group is the graph's."""
    rows = np.zeros((n, 2 * n), dtype=np.int8)
    for v in range(n):
        rows[v, v] = 1
    for u, v in edges:
        rows[u, n + v] = rows[v, n + u] = 1
    return rows


def _random_stabilizer_code(n: int, rank: int, seed: int) -> np.ndarray:
    """`rank` commuting `[X|Z]` rows: the Z checks of `|0...0>` after random H, S and CNOT layers."""
    rng = np.random.default_rng(seed)
    rows = np.zeros((rank, 2 * n), dtype=np.int8)
    rows[np.arange(rank), n + np.arange(rank)] = 1
    for _ in range(8 * n):
        gate = int(rng.integers(3))
        q, t = (int(value) for value in rng.choice(n, size=2, replace=False))
        if gate == 0:  # H: exchange X_q and Z_q
            rows[:, [q, n + q]] = rows[:, [n + q, q]]
        elif gate == 1:  # S: Z_q += X_q
            rows[:, n + q] ^= rows[:, q]
        else:  # CNOT q -> t: X_t += X_q, Z_q += Z_t
            rows[:, t] ^= rows[:, q]
            rows[:, n + q] ^= rows[:, n + t]
    return rows


def _block_sum(*codes: np.ndarray) -> np.ndarray:
    """The direct sum of `[X|Z]` codes, each on qubits of its own."""
    sizes = [code.shape[1] // 2 for code in codes]
    n = sum(sizes)
    out = np.zeros((sum(code.shape[0] for code in codes), 2 * n), dtype=np.int8)
    row = start = 0
    for code, size in zip(codes, sizes, strict=True):
        out[row : row + code.shape[0], start : start + size] = code[:, :size]
        out[row : row + code.shape[0], n + start : n + start + size] = code[:, size:]
        row += code.shape[0]
        start += size
    return out


def _commute(rows: np.ndarray) -> bool:
    n = rows.shape[1] // 2
    form = (rows[:, :n] @ rows[:, n:].T + rows[:, n:] @ rows[:, :n].T) % 2
    return not form.any()


CODES: dict[str, np.ndarray] = {
    "five-qubit": _five_qubit_code(),
    "422": css_rows(CODE_422)[0],
    "steane": _split_symp(*steane()),
    # Every stabilizer is I or Y on each qubit: an X/Z exchange anywhere fixes the code, so the two-block group is
    # 2^3 times larger.
    "y-repetition": pauli_rows("YYI", "IYY"),
    # The [[4,2,2]] code on qubits 0-3 and a free qubit 4, which no permutation moves and none exchanges.
    "free-qubit": pauli_rows("XXXXI", "ZZZZI"),
    "c5-graph-state": _graph_state(5, [(i, (i + 1) % 5) for i in range(5)]),
    "star-graph-state": _graph_state(4, [(0, 1), (0, 2), (0, 3)]),
    "random-5": _random_stabilizer_code(5, 3, seed=11),
    "random-6": _random_stabilizer_code(6, 4, seed=12),
    "random-7": _random_stabilizer_code(7, 5, seed=13),
    "zero-3": np.zeros((1, 6), dtype=np.int8),
    # Two Y-repetition codes and a free qubit: the direct-sum route assembles the group from its components.
    "direct-sum": pauli_rows("YYIIIII", "IYYIIII", "IIIYYII", "IIIIYYI"),
}


def _brute_force_group(rows: np.ndarray) -> set[tuple[int, ...]]:
    """Every qubit permutation `p` whose `p ⊕ p` keeps the rowspace, by testing all of them."""
    n = rows.shape[1] // 2
    rank = _gf2_rank(rows)
    group = set()
    for p in itertools.permutations(range(n)):
        columns = np.concatenate([np.asarray(p), n + np.asarray(p)])
        if _gf2_rank(np.vstack([rows, rows[:, columns]])) == rank:
            group.add(tuple(p))
    return group


def _qubit_permutations(result: dict, n: int) -> list[tuple[int, ...]]:
    """The returned generators, each checked to be `p ⊕ p` on the `[X|Z]` columns, as qubit permutations `p`."""
    out = []
    for generator in result["automorphisms"]["generators"]:
        g = np.asarray(generator, dtype=np.int64)
        assert g.shape == (2 * n,)
        assert np.all(g[:n] < n) and np.array_equal(g[n:], g[:n] + n), generator
        out.append(tuple(int(value) for value in g[:n]))
    return out


def _qubit_permutation_group(code: object, backend: str, **options: object) -> dict:
    return find_code_automorphisms(
        code, backend=backend, search_encoding="qubit_permutation", seed=1, threads=1, **{"kind": "qpcm", **options}
    )


def test_the_codes_are_stabilizer_codes() -> None:
    for name, rows in CODES.items():
        assert _commute(rows), name


@pytest.mark.parametrize("backend", GRAPH_BACKENDS)
@pytest.mark.parametrize("name", list(CODES))
def test_the_group_is_every_qubit_permutation_that_keeps_the_code(name: str, backend: str) -> None:
    rows = CODES[name]
    n = rows.shape[1] // 2
    result = _qubit_permutation_group(rows, backend)
    assert result["status"] == "ok"
    expected = _brute_force_group(rows)
    assert permutation_group_elements(_qubit_permutations(result, n), n) == expected
    assert result["automorphisms"]["order_int"] == len(expected)
    # The enumerated rowspace's classes prove the group whole; it is a subgroup of the local-Clifford group.
    assert result["raw"]["qubit_permutation_group_complete"] is True
    assert result["raw"]["search_encoding"] == "qubit_permutation"
    assert result["resolved"]["action"] == "qubit-permutation"
    assert result["automorphisms"]["group_scope"] == "complete-qubit-permutation-group"
    assert result["automorphisms"]["certificate"]["scope"] == "complete-qubit-permutation-group"


@pytest.mark.parametrize("decompose", [True, False])
def test_a_direct_sum_assembles_the_same_group(decompose: bool) -> None:
    rows = CODES["direct-sum"]
    result = _qubit_permutation_group(rows, "traces", decompose=decompose)
    expected = _brute_force_group(rows)
    assert permutation_group_elements(_qubit_permutations(result, 7), 7) == expected
    # S_3 on each Y-repetition code, their exchange, and the fixed free qubit.
    assert len(expected) == 72


@pytest.mark.parametrize("backend", GRAPH_BACKENDS)
def test_a_graph_state_has_its_graphs_group(backend: str) -> None:
    # The Petersen graph's 120 automorphisms are its state's qubit-permutation group, beyond brute force at n=10.
    outer = [(i, (i + 1) % 5) for i in range(5)]
    spokes = [(i, i + 5) for i in range(5)]
    inner = [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    result = _qubit_permutation_group(_graph_state(10, outer + spokes + inner), backend)
    assert result["automorphisms"]["order_int"] == 120
    assert result["raw"]["qubit_permutation_group_complete"] is True


@pytest.mark.parametrize("backend", GRAPH_BACKENDS)
@pytest.mark.parametrize("name", ["422", "steane", "hamming-15"])
def test_a_css_code_has_its_embedded_permutation_group(name: str, backend: str) -> None:
    if name == "hamming-15":
        h = np.array([[(column >> bit) & 1 for column in range(1, 16)] for bit in range(4)], dtype=np.int8)
        hx = hz = h
    elif name == "steane":
        hx, hz = steane()
    else:
        symp = css_rows(CODE_422)[0]
        hx, hz = symp[symp[:, 4:].sum(axis=1) == 0, :4], symp[symp[:, :4].sum(axis=1) == 0, 4:]
    n = hx.shape[1]
    ours = _qubit_permutation_group((hx, hz), backend, kind="css")
    spec = autkit.EmbeddingSpec(matrix=np.zeros((0, n), dtype=np.uint8), name="none")
    embedded = find_code_automorphisms((hx, hz), kind="embedded", embedding=spec, backend=backend, seed=1, threads=1)
    assert ours["automorphisms"]["order_int"] == embedded["automorphisms"]["order_int"]
    # The two generating sets generate one group: together they generate nothing larger.
    theirs = [list(g) for g in embedded["automorphisms"]["generators"]]
    mine = [list(p) for p in _qubit_permutations(ours, n)]
    joint, capped = _perm_group_order_from_generators(theirs + mine, n)
    assert not capped and joint == ours["automorphisms"]["order_int"]


@pytest.mark.parametrize("backend", GRAPH_BACKENDS)
@pytest.mark.parametrize("name", ["five-qubit", "y-repetition", "c5-graph-state", "random-6", "steane"])
def test_the_group_lies_in_the_two_block_group(name: str, backend: str) -> None:
    rows = CODES[name]
    n = rows.shape[1] // 2
    ours = _qubit_permutation_group(rows, backend)
    two_block = find_code_automorphisms(
        rows, kind="qpcm", backend=backend, search_encoding="two_block", seed=1, threads=1
    )
    order, two_block_order = ours["automorphisms"]["order_int"], two_block["automorphisms"]["order_int"]
    assert two_block_order % order == 0
    generators = [list(g) for g in two_block["automorphisms"]["generators"]] + [
        list(p) + [n + q for q in p] for p in _qubit_permutations(ours, n)
    ]
    joint, capped = _perm_group_order_from_generators(generators, 2 * n)
    assert not capped and joint == two_block_order
    if name == "y-repetition":
        assert (order, two_block_order) == (6, 48)


def test_a_sampled_search_states_that_nothing_proves_its_classes() -> None:
    # A trial budget keeps the plain sampler (no enumeration, no certification attempt): nothing proves its classes
    # complete, so the group is a validated subgroup, searched in the Pauli-weight metric.
    rows = CODES["steane"]
    result = _qubit_permutation_group(rows, "traces", max_exhaustive_rows=0, trials=2000)
    assert result["status"] == "ok"
    assert result["raw"]["qubit_permutation_group_complete"] is False
    assert result["raw"]["invariant_metric"] == "block-support"
    assert result["automorphisms"]["certificate"]["scope"] == "qubit-permutation-subgroup-of-code-automorphisms"
    assert len(_brute_force_group(rows)) % result["automorphisms"]["order_int"] == 0


@pytest.mark.parametrize("twist", [False, True], ids=["relabelled-copy", "hadamard-twisted-copy"])
def test_a_direct_sum_of_searched_components_assembles_the_same_group(twist: bool) -> None:
    # Five-qubit components are too large to enumerate with the axes fixed, so the component route searches them and
    # compares the two in a joint run under the same colours; Steane gives the sum a second signature. A Hadamard on
    # one qubit of the copy keeps a two-block isomorphism but leaves none by qubit permutation alone.
    five = _five_qubit_code().astype(np.int8)
    if twist:
        other = five.copy()
        other[:, [0, 5]] = other[:, [5, 0]]
    else:
        p = np.array([2, 0, 4, 1, 3])
        other = five[:, np.concatenate([p, p + 5])]
    rows = _block_sum(five, other, CODES["steane"])
    results = {decompose: _qubit_permutation_group(rows, "traces", decompose=decompose) for decompose in (True, False)}
    assert results[True]["raw"]["direct_sum"]["route"] == "component-groups"
    orders = {decompose: result["automorphisms"]["order_int"] for decompose, result in results.items()}
    single = {
        name: _qubit_permutation_group(code, "traces")["automorphisms"]["order_int"]
        for name, code in (("five", five), ("other", other), ("steane", CODES["steane"]))
    }
    swap = 1 if twist else 2
    assert orders[True] == orders[False] == single["five"] * single["other"] * swap * single["steane"]
    generators = [list(g) for result in results.values() for g in result["automorphisms"]["generators"]]
    joint, capped = _perm_group_order_from_generators(generators, rows.shape[1])
    assert not capped and joint == orders[True]


def test_a_code_above_the_enumeration_rank_is_proved_on_the_tripled_lift() -> None:
    # The k=0 code-table codes start above the enumeration rank; the certification attempt on the rows' tripled lift
    # proves their Pauli-weight classes complete, and with them the group (which lies in the two-block group).
    rows = np.asarray(repo_code("codetables_qecc/n31k0")["s"], dtype=np.int8)
    assert _gf2_rank(rows) == 31
    ours = _qubit_permutation_group(rows, "traces")
    two_block = find_code_automorphisms(
        rows, kind="qpcm", backend="traces", search_encoding="two_block", seed=1, threads=1
    )
    raw = ours["raw"]
    assert ours["status"] == "ok"
    assert two_block["automorphisms"]["order_int"] % ours["automorphisms"]["order_int"] == 0
    assert raw["qubit_permutation_group_complete"] is True
    assert raw["invariant_metric"] == "block-support"


def test_a_css_code_above_the_enumeration_rank_matches_its_certified_css_group() -> None:
    # The embedded route certifies the CSS permutation group of the [[48,6]] hyperbolic surface code by BZ on its
    # classical sides; the qubit-permutation search proves the same group on the rows' tripled lift.
    code = repo_code("hyperbolic/surface_n48_k6")
    hx, hz = np.asarray(code["hx"], dtype=np.uint8), np.asarray(code["hz"], dtype=np.uint8)
    n = hx.shape[1]
    ours = _qubit_permutation_group((hx, hz), "traces", kind="css")
    spec = autkit.EmbeddingSpec(matrix=np.zeros((0, n), dtype=np.uint8), name="none")
    embedded = find_code_automorphisms((hx, hz), kind="embedded", embedding=spec, backend="traces", seed=1, threads=1)
    assert embedded["automorphisms"]["group_scope"] == "full-code-group"
    assert ours["automorphisms"]["order_int"] == embedded["automorphisms"]["order_int"] == 192
    assert ours["raw"]["qubit_permutation_group_complete"] is True
    generators = [list(g) for g in embedded["automorphisms"]["generators"]]
    generators += [list(p) for p in _qubit_permutations(ours, n)]
    joint, capped = _perm_group_order_from_generators(generators, n)
    assert not capped and joint == 192


def test_a_graph_large_enough_for_the_helper_keeps_the_axes_apart() -> None:
    # Sixteen Y-repetition qubits give 32 column vertices and 120 support vertices, above the in-process limit, so the
    # graph_aut helper searches the graph. Every permutation keeps the code and every X/Z exchange fixes it: only the
    # colours keep the group at 16! rather than the two-block 2^16 * 16!.
    n = 16
    rows = pauli_rows(*("I" * i + "YY" + "I" * (n - i - 2) for i in range(n - 1)))
    ours = _qubit_permutation_group(rows, "traces")
    two_block = find_code_automorphisms(
        rows, kind="qpcm", backend="traces", search_encoding="two_block", seed=1, threads=1
    )
    assert ours["raw"]["binding_transport"] == "subprocess"
    assert ours["automorphisms"]["order_int"] == math.factorial(n)
    assert two_block["automorphisms"]["order_int"] == 2**n * math.factorial(n)
    assert ours["raw"]["qubit_permutation_group_complete"] is True


def test_the_encoding_selects_traces_when_no_backend_is_given() -> None:
    # The encoding needs column colours, so with the backend left unset it runs on Traces; other encodings keep
    # Desauto.
    rows = CODES["five-qubit"]
    ours = find_code_automorphisms(rows, kind="qpcm", search_encoding="qubit_permutation", seed=1, threads=1)
    assert ours["resolved"]["resolved_backend"] == "traces"
    assert ours["automorphisms"]["order_int"] == len(_brute_force_group(rows))
    two_block = find_code_automorphisms(rows, kind="qpcm", search_encoding="two_block", seed=1, threads=1)
    assert two_block["resolved"]["resolved_backend"] == "desauto"


def test_an_explicit_desauto_backend_raises_naming_traces() -> None:
    with pytest.raises(ValueError, match="runs on Traces"):
        find_code_automorphisms(
            CODES["five-qubit"], kind="qpcm", backend="desauto", search_encoding="qubit_permutation"
        )


def _command_line(code: Path, *extra: str) -> list[str]:
    return ["--code", str(code), "--kind", "qpcm", "--search-encoding", "qubit_permutation", "--threads", "1", *extra]


def test_the_command_line_expresses_the_encoding(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from autkit.console.automorphisms import main

    rows = CODES["five-qubit"]
    code = tmp_path / "five_qubit.txt"
    code.write_text(f"{rows.shape[0]} {rows.shape[1]}\n{matrix_text(rows)}\n", encoding="utf-8")
    # No --backend: the command selects Traces for this encoding, as the function does.
    assert main(_command_line(code)) == 0
    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert result["resolved"]["resolved_backend"] == "traces"
    assert result["resolved"]["action"] == "qubit-permutation"
    assert result["raw"]["search_encoding"] == "qubit_permutation"
    assert result["automorphisms"]["order_int"] == len(_brute_force_group(rows))
    assert main(_command_line(code, "--backend", "nauty")) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["resolved"]["resolved_backend"] == "nauty"
    with pytest.raises(ValueError, match="runs on Traces"):
        main(_command_line(code, "--backend", "desauto"))


def _qecc_k0(code: str) -> np.ndarray:
    from benchmarking._common import read_dataset

    return next(np.asarray(case["matrix"], dtype=np.int8) for case in read_dataset("qecc_k0") if case["code"] == code)


@pytest.mark.parametrize("encoding", ["qubit_permutation", "two_block"])
def test_a_cyclic_k0_code_keeps_its_dihedral_group_on_the_graph_lanes(encoding: str) -> None:
    # The sampled classes of n65k0 (Pauli weights 16 and 17) are invariant under its 65 shifts and 65 reflections.
    # Ten of its defining rows have Hamming weights within the retained rows' but heavier Pauli weights; matched by
    # Hamming weight they joined the graph support and left the identity alone.
    result = find_code_automorphisms(
        _qecc_k0("n65k0"), kind="qpcm", search_encoding=encoding, backend="traces", threads=1
    )
    assert result["automorphisms"]["order_int"] == 130
    assert result["raw"]["graph_support_weight_matched_original_rows_added"] == 0
    group = permutation_group_elements(_qubit_permutations(result, 65), 65)
    assert len(group) == 130 and tuple((q + 1) % 65 for q in range(65)) in group


@pytest.mark.parametrize(
    ("encoding", "backend"),
    [("qpcm", "desauto"), ("qpcm", "traces"), ("two_block", "traces"), ("qubit_permutation", "traces")],
)
def test_every_route_reports_its_search_stop_where_the_guide_says(encoding: str, backend: str) -> None:
    # A search cut by its cutoff stops at "timeout", in raw["low_weight_stop_reason"] on the graph lanes as on Desauto.
    result = find_code_automorphisms(
        _qecc_k0("n90k0"),
        kind="qpcm",
        search_encoding=encoding,
        backend=backend,
        threads=1,
        low_weight_timeout_sec=0.5,
        engine_options={"certify": False},
    )
    assert result["raw"]["low_weight_stop_reason"] == "timeout"


@pytest.mark.parametrize(("encoding", "backend"), [("qpcm", "desauto"), ("qubit_permutation", "traces")])
def test_a_search_with_no_timer_reports_the_stop_that_ended_it(encoding: str, backend: str) -> None:
    # n31k0, certification off: the sampler ends at the default saturation stop, reported where a cut search's is.
    result = find_code_automorphisms(
        _qecc_k0("n31k0"),
        kind="qpcm",
        search_encoding=encoding,
        backend=backend,
        threads=1,
        engine_options={"certify": False},
    )
    assert result["raw"]["low_weight_stop_reason"] == "saturated"
