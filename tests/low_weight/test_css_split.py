"""The ``css-split`` and ``lc-css-split`` low-weight search representations."""

from __future__ import annotations

import hashlib
import itertools
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import (
    CODE_422,
    _assert_rows_reduce_to_zero,
    _axis_apply_oracle,
    _bb,
    _five_qubit_code,
    _gf2_rank,
    _global_pauli_classes,
    _qgpu,
    _row_set,
    _rowspace,
    _split_symp,
    _tripled,
    golay24,
    hamming_parity,
)

import autkit.low_weight.css_split as css_split
from autkit._linalg.gf2_rref import gf2_rref_rows
from autkit.automorphism.automorphism_finder import find_automorphisms
from autkit.automorphism.search_pipeline import _find_automorphisms_impl
from autkit.bindings import _runtime as binding_runtime
from autkit.low_weight import finalization as low_weight_common_finalization
from autkit.low_weight.css_split import (
    CssSplitOutputLimitError,
    css_rowspace_decompose,
    generate_css_split_low_weight,
    pair_complete_css_rows,
    require_css_presentation,
)
from autkit.low_weight.exceptions import RepresentationNotApplicableError
from autkit.low_weight.lc_css import (
    LC_CSS_MISS_PREFIX,
    LcCssBudget,
    _AxisDefectEvaluator,
    _consistent_subset_starts,
    _enumeration_harvest,
    _enumeration_plan,
    _ExactEvalBudget,
    _pairwise_relations,
    _relation_plan,
    _rowspace_blocks,
    detect_lc_css_axis_maps,
    relation_stage_bytes,
)
from autkit.low_weight.stern_ge_low_weight import run_stern_low_weight
from autkit.low_weight.symplectic_representation import (
    apply_axis_maps,
    lift_symplectic_rows_to_tripled,
    require_certified_tripled_representation,
)
from autkit.quantum.codeword_store import load_low_weight_codewords, save_low_weight_codewords
from autkit.quantum.pauli_tableau import run_qpcm_automorphism_native
from autkit.runtime.matrix_runtime_io import read_native_matrix

needs_native = pytest.mark.skipif(
    not binding_runtime.has_executable(binding_runtime.DESAUTO_WRAPPER_PATH), reason="desauto helper unavailable"
)

SEED = 7
STAB = {"stab_trials": 512, "stab_target": 12}
STAB_SMALL = {"stab_trials": 64, "stab_target": 4}

STEANE = hamming_parity(3)
C422 = CODE_422["hx"]
# Overlapping-support witness: global classes {4: 4, 6: 4, 8: 7}; class 6 is a
# union of supports, invisible to both pure sides.
OVERLAP_HX = np.array([[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]], dtype=np.int8)
OVERLAP_HZ = np.array([[1, 1, 0, 0, 1, 1, 0, 0], [0, 0, 1, 1, 0, 0, 1, 1]], dtype=np.int8)
DISJOINT_HX = np.array([[1, 0]], dtype=np.int8)
DISJOINT_HZ = np.array([[0, 1]], dtype=np.int8)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _qpcm(hx: np.ndarray, hz: np.ndarray) -> np.ndarray:
    """Tripled ``[X | Z | X+Z]`` QPCM with split (pure) generator rows."""
    return _tripled(_split_symp(hx, hz))


def _pauli_weight(row: np.ndarray, n: int) -> int:
    return int(np.count_nonzero(row[:n].astype(bool) | row[n : 2 * n].astype(bool)))


def _projected_classes(rows: np.ndarray, n: int, basis: np.ndarray | None = None) -> dict[int, set[bytes]]:
    """Tripled rows -> ``[X | Z]`` keys bucketed by Pauli support; checks the tripled form."""
    rows = np.atleast_2d(np.asarray(rows, dtype=np.int8)) & 1
    assert rows.shape[1] == 3 * n, "stores and dumps stay tripled-width"
    assert np.array_equal(rows[:, 2 * n :], rows[:, :n] ^ rows[:, n : 2 * n]), "third block must equal X xor Z"
    projected = rows[:, : 2 * n]
    if basis is not None:
        _assert_rows_reduce_to_zero(basis, projected)
    classes: dict[int, set[bytes]] = {}
    for row in projected:
        weight = _pauli_weight(row, n)
        if weight:
            classes.setdefault(weight, set()).add(np.ascontiguousarray(row, dtype=np.int8).tobytes())
    return dict(sorted(classes.items()))


def _dumped_classes(dump: Path, n: int, basis: np.ndarray | None = None) -> dict[int, set[bytes]]:
    return _projected_classes(read_native_matrix(str(dump)), n, basis)


def _run(
    qpcm: np.ndarray,
    representation: str | None = "css-split",
    *,
    dump: Path | None = None,
    stab: dict[str, int] = STAB,
    **kwargs: object,
) -> dict[str, object]:
    """Generation-only (``backend='none'``) Stern run on a tripled QPCM."""
    if dump is not None:
        kwargs["engine_options"] = {**dict(kwargs.get("engine_options") or {}), "dump_vectors_path": str(dump)}
    if representation is not None:
        kwargs["low_weight_representation"] = representation
    kwargs.setdefault("low_weight_method", "stern")
    return find_automorphisms(qpcm, backend="none", tb=3, seed=SEED, threads=1, **stab, **kwargs)


def _native_order(symp: np.ndarray, representation: str, tmp: Path, method: str = "stern") -> tuple[int, dict]:
    _, order, payload = run_qpcm_automorphism_native(
        symp,
        seed=SEED,
        threads=1,
        low_weight_method=method,
        low_weight_representation=representation,
        max_exhaustive_rows=0,  # search: a code this small is otherwise enumerated, not searched
        tmp_dir=str(tmp),
        **STAB,  # stop once the classes are stable rather than at the search cutoff
    )
    return int(order), payload


def _lane_payload(rank: int, evaluations: int = 1) -> dict[str, object]:
    """Minimal side-lane payload in the Stern spelling."""
    return {
        "completion_exact": False,
        "input_rank": int(rank),
        "native_params": {"iterCount": evaluations, "lowWeightTimeoutSec": 0.0, "stabTrials": 1, "stabTarget": 0},
        "low_weight_trials_done": evaluations,
        "low_weight_stability_enabled": False,
        "low_weight_stop_reason": "trial-budget",
    }


def _true_exactness_claims(value: object, path: str = "css_split") -> list[str]:
    claims: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            key_text = str(key)
            if (
                isinstance(child, (bool, np.bool_))
                and bool(child)
                and (key_text == "exact" or key_text.endswith(("_exact", "_complete")))
            ):
                claims.append(child_path)
            claims.extend(_true_exactness_claims(child, child_path))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            claims.extend(_true_exactness_claims(child, f"{path}[{index}]"))
    return claims


def _invertible_mix(rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    count = rows.shape[0]
    while True:
        transform = rng.integers(0, 2, size=(count, count), dtype=np.int8)
        if _gf2_rank(transform) == count:
            return ((transform.astype(np.int64) @ rows.astype(np.int64)) % 2).astype(np.int8)


def _mixed_row_count(symp: np.ndarray) -> int:
    n = symp.shape[1] // 2
    return int((symp[:, :n].any(axis=1) & symp[:, n:].any(axis=1)).sum())


def _scramble(symp: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-qubit LC scramble + invertible row mixing (deterministic)."""
    rng = np.random.default_rng(seed)
    true_ids = rng.integers(0, 6, size=symp.shape[1] // 2, dtype=np.uint8)
    return _invertible_mix(apply_axis_maps(symp, true_ids).astype(np.int8), rng), true_ids


def _scrambled_steane() -> np.ndarray:
    return _scramble(_split_symp(STEANE, STEANE), seed=31)[0]


def _scrambled_qgpu24() -> np.ndarray:
    return _scramble(_split_symp(*_qgpu("24_8_3")), seed=33)[0]


def _assert_exactly_css(matrix: np.ndarray, map_ids: np.ndarray, expected_rank: int) -> None:
    """Re-verify a claimed success independently of the detector's own claim."""
    _, _, s, a, b = css_rowspace_decompose(apply_axis_maps(matrix, map_ids))
    assert a + b == s == expected_rank


# ---------------------------------------------------------------------------
# Flag policy, certificate, decomposition and purification
# ---------------------------------------------------------------------------


def test_certificate_rejects_non_tripled_for_css_split() -> None:
    tripled = lift_symplectic_rows_to_tripled(_split_symp(C422, C422))
    assert require_certified_tripled_representation(tripled, 3, representation="css-split") == 4
    with pytest.raises(ValueError, match="css-split.*tripled certificate"):
        require_certified_tripled_representation(_split_symp(C422, C422), 2, representation="css-split")
    broken = tripled.copy()
    broken[0, -1] ^= 1
    with pytest.raises(ValueError, match="tripled certificate"):
        require_certified_tripled_representation(broken, 3, representation="css-split")


@pytest.mark.parametrize("representation", ["css-split", "lc-css-split"])
def test_flag_policy_via_find_automorphisms(representation: str) -> None:
    classical_matrix = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    with pytest.raises(ValueError, match="applies to kind='css' or 'qpcm'"):
        find_automorphisms(
            classical_matrix,
            backend="none",
            tb=1,
            low_weight_method="stern",
            low_weight_representation=representation,
        )
    tripled = _qpcm(STEANE, STEANE)
    with pytest.raises(ValueError, match="unknown low_weight_method"):
        find_automorphisms(
            tripled, backend="none", tb=3, low_weight_method="not-a-method", low_weight_representation=representation
        )
    with pytest.raises(ValueError, match="low_weight_representation"):
        find_automorphisms(
            tripled, backend="none", tb=3, low_weight_method="stern", low_weight_representation="css-pair"
        )
    # Explicit vectors replace the search, so a split search cannot ride along.
    with pytest.raises(ValueError, match=r"cannot be combined with supplied rows"):
        find_automorphisms(
            tripled,
            vectors=tripled,
            backend="none",
            tb=3,
            low_weight_method="stern",
            low_weight_representation=representation,
            low_weight_class_count=-3,
        )


@pytest.mark.parametrize("representation", ["css-split", "lc-css-split"])
@pytest.mark.parametrize("method", [None, "stern"])
def test_a_side_above_the_certification_rank_is_searched_at_default_settings(
    representation: str, method: str | None
) -> None:
    import autkit

    # Each side has rank 24: above the certification rank (20), within the enumeration rank (28). A side came back
    # certified by BZ, without the searched rank its cross-check reads, and the call raised.
    hx, hz = _qgpu("56_8_7")
    assert _gf2_rank(hx) == _gf2_rank(hz) == 24
    result = autkit.find_code_automorphisms(
        (hx, hz), kind="css", low_weight_method=method, low_weight_representation=representation, threads=2
    )
    assert result["status"] == "ok"
    assert result["automorphisms"]["order_int"] == 28
    sides = result["raw"]["css_split"]["sides"]
    assert {side: sides[side]["input_rank"] for side in ("x", "z")} == {"x": 24, "z": 24}


def test_css_presentation_splits_and_rejects_non_css() -> None:
    got_hx, got_hz, purification = require_css_presentation(_qpcm(STEANE, STEANE))
    assert _row_set(got_hx) == _row_set(STEANE) == _row_set(got_hz)
    assert purification == {"applied": False}
    # Empty side: a Z-only presentation splits with an empty X side.
    hx, hz, purification = require_css_presentation(_qpcm(np.zeros((0, 7), dtype=np.int8), STEANE))
    assert hx.shape[0] == 0 and _row_set(hz) == _row_set(STEANE)
    assert purification == {"applied": False}
    # [[5,1,3]] has no nonzero pure stabilizer: rejected with the defect diagnostics,
    # both directly and through the public entry point.
    tripled_513 = _tripled(_five_qubit_code())
    with pytest.raises(RepresentationNotApplicableError, match=r"dim S_X \+ dim S_Z = 0 \+ 0 = 0 < 4 = dim S"):
        require_css_presentation(tripled_513)
    with pytest.raises(RepresentationNotApplicableError, match=r"defect r = 4.*'symplectic'"):
        find_automorphisms(
            tripled_513, backend="none", tb=3, low_weight_method="stern", low_weight_representation="css-split"
        )
    with pytest.raises(ValueError, match="commuting CSS sides"):
        require_css_presentation(_qpcm(np.array([[1, 0, 0, 0]], np.int8), np.array([[1, 1, 0, 0]], np.int8)))


def test_rowspace_decomposition_witnesses_and_edge_cases() -> None:
    hx, hz, s, a, b = css_rowspace_decompose(_five_qubit_code())
    assert (s, a, b) == (4, 0, 0)
    assert hx.shape == hz.shape == (0, 5)
    # Enumeration lock: the 16-element group has ZERO pure nonzero elements.
    words = _rowspace(_five_qubit_code())
    x_any, z_any = words[:, :5].any(axis=1), words[:, 5:].any(axis=1)
    assert int((x_any ^ z_any).sum()) == 0

    hx, hz, s, a, b = css_rowspace_decompose(_split_symp(STEANE, STEANE))
    assert (s, a, b) == (6, 3, 3)
    assert _gf2_rank(np.vstack([hx, STEANE])) == _gf2_rank(hx) == 3
    # QGPU-24 ships 24 generator rows of rank 16: redundancy is immaterial.
    gx, gz = _qgpu("24_8_3")
    assert css_rowspace_decompose(_split_symp(gx, gz))[2:] == (16, 8, 8)

    assert css_rowspace_decompose(np.array([[1, 0]], dtype=np.int8))[2:] == (1, 1, 0)
    assert css_rowspace_decompose(np.array([[1, 1]], dtype=np.int8))[2:] == (1, 0, 0)  # {I, Y}: not CSS
    z_only = _split_symp(np.zeros((0, 7), dtype=np.int8), STEANE)
    assert css_rowspace_decompose(z_only)[2:] == (3, 0, 3)
    assert css_rowspace_decompose(np.vstack([z_only, z_only]))[2:] == (3, 0, 3)
    assert css_rowspace_decompose(np.zeros((2, 8), dtype=np.int8))[2:] == (0, 0, 0)
    with pytest.raises(ValueError, match="2n columns"):
        css_rowspace_decompose(np.array([[1, 0, 1]], dtype=np.int8))


@pytest.mark.parametrize("name", ["steane", "qgpu24"])
def test_purify_mixed_presentation_exact_group(name: str) -> None:
    symp = _split_symp(STEANE, STEANE) if name == "steane" else _split_symp(*_qgpu("24_8_3"))
    mixed = _invertible_mix(symp, np.random.default_rng(11))
    assert _mixed_row_count(mixed) > 0
    got_hx, got_hz, purification = require_css_presentation(_tripled(mixed))
    purified = _split_symp(got_hx, got_hz)
    # Exact at the group level: the purified basis generates EXACTLY the original rowspace.
    rank = _gf2_rank(symp)
    assert _gf2_rank(purified) == rank == _gf2_rank(np.vstack([purified, symp, mixed]))
    assert purification["applied"] is True
    assert purification["mixed_generator_rows"] == _mixed_row_count(mixed)
    assert int(purification["a"]) + int(purification["b"]) == int(purification["s"]) == rank
    re_hx, re_hz, re_purification = require_css_presentation(_tripled(purified))
    assert _row_set(re_hx) == _row_set(got_hx) and _row_set(re_hz) == _row_set(got_hz)
    assert re_purification == {"applied": False}


# ---------------------------------------------------------------------------
# Pair completion join and the pair theorem
# ---------------------------------------------------------------------------


def test_pair_completion_join_paths() -> None:
    # Equal-support all-Y fast path.
    row = np.array([[1, 1, 1, 1]], dtype=np.int8)
    mixed, stats = pair_complete_css_rows(row, row, weights_keep=[4])
    assert mixed.tolist() == [[1, 1, 1, 1, 1, 1, 1, 1]]
    assert stats["equal_support_hash_buckets"] == 1 and stats["survivors"] == 1 and stats["exact"] is True

    # Bucket skip: weight-1 rows only reach union weights in [1, 2].
    x = np.array([[1, 0, 0, 0, 0, 0]], dtype=np.int8)
    z = np.array([[0, 1, 0, 0, 0, 0]], dtype=np.int8)
    mixed, stats = pair_complete_css_rows(x, z, weights_keep=[6])
    assert mixed.shape[0] == 0
    assert stats["bucket_pairs_skipped"] == 1 and stats["bucket_pairs_scanned"] == 0

    # Blocked scan path: overlapping supports, union weight filter.
    x3 = np.array([[1, 1, 0, 0], [1, 0, 1, 0]], dtype=np.int8)
    z3 = np.array([[0, 1, 1, 0], [1, 1, 1, 1]], dtype=np.int8)
    mixed, stats = pair_complete_css_rows(x3, z3, weights_keep=[3, 4])
    expected = {
        np.hstack([xr, zr]).astype(np.int8).tobytes()
        for xr in x3
        for zr in z3
        if int((xr.astype(bool) | zr.astype(bool)).sum()) in {3, 4}
    }
    assert _row_set(mixed) == expected and stats["survivors"] == len(expected)

    # Empty inputs keep their declared width; ambiguous widths are rejected.
    mixed, stats = pair_complete_css_rows(np.zeros((0, 2), np.int8), np.array([[1, 0]], np.int8), weights_keep={1})
    assert mixed.shape == (0, 4) and stats["exact"] is True
    with pytest.raises(ValueError, match="equal-width"):
        pair_complete_css_rows([], np.array([[1, 0]], dtype=np.int8), weights_keep={1})


def test_pair_completion_output_guard_is_distinct_atomic_and_reported() -> None:
    eye = np.eye(2, dtype=np.int8)
    with pytest.raises(CssSplitOutputLimitError, match="never silently split") as excinfo:
        pair_complete_css_rows(eye, eye, weights_keep={1, 2}, output_byte_cap=15)
    report = excinfo.value.report
    assert report["candidate_guard"] > 4
    assert report["output_byte_guard"] == 15
    assert report["output_materialization_cap_hit"] is True
    assert (report["output_bytes"], report["survivors"], report["exact"]) == (12, 3, False)

    mixed, complete = pair_complete_css_rows(eye, eye, weights_keep={1, 2}, output_byte_cap=16)
    assert mixed.shape == (4, 4)
    assert complete["output_materialization_cap_hit"] is False and complete["exact"] is True


_EYE1 = np.eye(1, dtype=np.int8)
_EYE2 = np.eye(2, dtype=np.int8)


@pytest.mark.parametrize(
    "x,z,kwargs",
    [
        *[(_EYE1, _EYE1, {"weights_keep": {1}, "output_byte_cap": cap}) for cap in (-1, True, 1.5)],
        *[(_EYE2, _EYE2, {"weights_keep": weights}) for weights in ([1.0], ["1"], [True], [0], [-1], [1, 3])],
        *[(_EYE2, _EYE2, {"weights_keep": {1}, "block_rows": rows}) for rows in (0, -1, True, 1.0)],
        *[
            (bad, np.asarray([[1, 0]], dtype=np.int8), {"weights_keep": {1}})
            for bad in (
                np.asarray([[0.5, 1.0]]),
                np.asarray([[2, 0]], dtype=np.int64),
                np.asarray([[np.nan, 0.0]]),
                np.asarray([["1", "0"]]),
            )
        ],
    ],
)
def test_pair_completion_rejects_invalid_inputs(x: np.ndarray, z: np.ndarray, kwargs: dict) -> None:
    """Lossy caps, weights, block sizes and non-binary rows are refused, never truncated."""
    with pytest.raises((TypeError, ValueError)):
        pair_complete_css_rows(x, z, **kwargs)


def test_pair_completion_survivors_are_distinct_without_a_key_set() -> None:
    """Repeated input rows collapse before the join, so every retained pair is new."""
    rng = np.random.default_rng(3)
    x = rng.integers(0, 2, (40, 12), dtype=np.int8)
    z = rng.integers(0, 2, (40, 12), dtype=np.int8)
    mixed, report = css_split.pair_complete_css_rows(np.vstack([x, x]), np.vstack([z, z]), weights_keep={4, 5, 6})
    assert report["survivors"] == mixed.shape[0] > 0
    assert len({row.tobytes() for row in mixed}) == mixed.shape[0]
    assert "duplicate_survivors_removed" not in report
    assert report["packed_survivor_key_bytes"] < report["output_bytes"]


def _pauli_class_histogram(x_words: np.ndarray, z_words: np.ndarray, wmax: int) -> dict[tuple[int, str], int]:
    """(pauli weight, type) histogram of {(x, z)} pairs with union weight <= wmax."""
    hist: dict[tuple[int, str], int] = {}
    for x in x_words:
        sx = x.astype(bool)
        for z in z_words:
            sz = z.astype(bool)
            union = int((sx | sz).sum())
            if union == 0 or union > wmax:
                continue
            kind = "X" if not sz.any() else ("Z" if not sx.any() else "M")
            hist[(union, kind)] = hist.get((union, kind), 0) + 1
    return hist


@pytest.mark.parametrize(
    "name,hx,hz",
    [
        ("c422", C422, C422),
        ("steane", STEANE, STEANE),
        pytest.param("qgpu24", *_qgpu("24_8_3"), marks=pytest.mark.medium),
    ],
)
def test_pair_theorem_enumeration_equality(name: str, hx: np.ndarray, hz: np.ndarray) -> None:
    """Pair assembly == direct S_X (+) S_Z enumeration, full and truncated."""
    n = hx.shape[1]
    x_words, z_words = _rowspace(hx), _rowspace(hz)
    exact_full = _pauli_class_histogram(x_words, z_words, n)

    def assembled(wmax: int) -> dict[tuple[int, str], int]:
        return _pauli_class_histogram(x_words[x_words.sum(axis=1) <= wmax], z_words[z_words.sum(axis=1) <= wmax], wmax)

    assert assembled(n) == exact_full, name
    weights = sorted({key[0] for key in exact_full})
    w_trunc = weights[min(2, len(weights) - 1)]
    exact_trunc = {key: count for key, count in exact_full.items() if key[0] <= w_trunc}
    assert assembled(w_trunc) == exact_trunc, name

    # The join reproduces exactly the mixed part of the truncated class.
    x_keep = x_words[(x_words.sum(axis=1) > 0) & (x_words.sum(axis=1) <= w_trunc)]
    z_keep = z_words[(z_words.sum(axis=1) > 0) & (z_words.sum(axis=1) <= w_trunc)]
    mixed, stats = pair_complete_css_rows(x_keep, z_keep, weights_keep=list(range(1, w_trunc + 1)))
    expected_mixed = sum(count for (_weight, kind), count in exact_trunc.items() if kind == "M")
    assert stats["survivors"] == int(mixed.shape[0]) == expected_mixed, name


# ---------------------------------------------------------------------------
# Global Pauli prefix through the public entry point
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hx,hz,class_count,expected",
    [
        (OVERLAP_HX, OVERLAP_HZ, 2, [4, 6]),
        (OVERLAP_HX, OVERLAP_HZ, 4, [4, 6, 8]),
        (DISJOINT_HX, DISJOINT_HZ, 3, [1, 2]),
        (np.array([[1, 1, 0, 0]], np.int8), np.array([[0, 0, 1, 1]], np.int8), 2, [2, 4]),
    ],
)
def test_retained_classes_are_the_global_prefix_and_are_complete(
    hx: np.ndarray, hz: np.ndarray, class_count: int, expected: list[int], tmp_path: Path
) -> None:
    """``class_count=N`` retains the N lowest GLOBAL classes, each complete."""
    n = int(hx.shape[1])
    dump = tmp_path / "rows.bmat"
    result = _run(_qpcm(hx, hz), dump=dump, low_weight_class_count=class_count)
    assert result["retained_weight_classes"] == expected

    oracle = _global_pauli_classes(hx, hz)
    assert _dumped_classes(dump, n) == {weight: oracle[weight] for weight in expected}
    disclosure = result["css_split"]
    assert disclosure["global_pauli_classes"] == {str(weight): len(oracle[weight]) for weight in expected}
    assert result["completion_exact"] is True
    assert disclosure["global_prefix_complete"] is True
    assert disclosure["side_prefix_complete_x"] is True
    assert disclosure["side_prefix_complete_z"] is True
    assert disclosure["pair_completion_exact"] is True
    assert disclosure["selection_policy"] == "global-prefix"
    assert int(disclosure["global_pauli_frontier_weight"]) == max(expected)
    assert int(disclosure["global_pauli_certified_through"]) >= max(expected)
    assert disclosure["requested_class_count"] == class_count
    assert disclosure["delivered_class_count"] == len(expected)
    assert {"pair_ceiling", "certified_complete", "retained_pauli_weights"}.isdisjoint(disclosure)


@pytest.mark.parametrize("class_count", [1, 2])
def test_lc_scrambled_mixed_presentation_inverse_maps_exact_original_classes(tmp_path: Path, class_count: int) -> None:
    """LC-CSS output is the brute-force class prefix in the supplied frame."""
    pure = _split_symp(STEANE, STEANE)
    rng = np.random.default_rng(31)
    map_ids = rng.integers(0, 6, size=7, dtype=np.uint8)
    mixed_presentation = _invertible_mix(_axis_apply_oracle(pure, map_ids), rng)
    assert _mixed_row_count(mixed_presentation) > 0
    oracle: dict[int, set[bytes]] = {}
    for row in _rowspace(mixed_presentation):
        weight = _pauli_weight(row, 7)
        if weight:
            oracle.setdefault(weight, set()).add(np.ascontiguousarray(row).tobytes())
    expected = sorted(oracle)[:class_count]

    dump = tmp_path / "lc.bmat"
    payload = _run(
        _tripled(mixed_presentation), "lc-css-split", dump=dump, stab=STAB_SMALL, low_weight_class_count=class_count
    )
    assert payload["retained_weight_classes"] == expected
    assert _dumped_classes(dump, 7) == {weight: oracle[weight] for weight in expected}
    assert payload["css_split"]["global_prefix_complete"] is True
    assert payload["css_split"]["pair_completion_exact"] is True
    assert payload["lc_css_split"]["verified"] is True
    assert payload["lc_css_split"]["rows_inverse_mapped_to_original_frame"] is True


def _random_independent_rows(
    rng: np.random.Generator, *, rank: int, cols: int, orthogonal_to: np.ndarray | None = None
) -> np.ndarray:
    rows = np.zeros((0, cols), dtype=np.int8)
    while rows.shape[0] < rank:
        candidate = rng.integers(0, 2, size=cols, dtype=np.int8)
        if not candidate.any():
            continue
        if orthogonal_to is not None and np.any((orthogonal_to.astype(np.int64) @ candidate.astype(np.int64)) & 1):
            continue
        proposed = np.vstack([rows, candidate])
        if _gf2_rank(proposed) > rows.shape[0]:
            rows = proposed
    return rows


def _random_mixed_css_case(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seeded commuting CSS sides plus a cross-side mixed presentation of the same rowspace."""
    rng = np.random.default_rng(seed)
    index = int(seed) - 1600
    n = 6 + index % 5
    rank_x = 1 + index % 4
    rank_z = 1 + ((index // 4) + index) % min(4, n - rank_x)
    hx = _random_independent_rows(rng, rank=rank_x, cols=n)
    hz = _random_independent_rows(rng, rank=rank_z, cols=n, orthogonal_to=hx)
    pure = _split_symp(hx, hz)
    total = rank_x + rank_z
    while True:
        transform = rng.integers(0, 2, size=(total, total), dtype=np.int8)
        if _gf2_rank(transform) != total or not transform[:rank_x, rank_x:].any():
            continue
        if not transform[rank_x:, :rank_x].any():
            continue
        mixed = ((transform.astype(np.int64) @ pure.astype(np.int64)) & 1).astype(np.int8)
        if _mixed_row_count(mixed):
            return hx, hz, mixed


@pytest.mark.parametrize("case_seed", [1600, 1603, 1606])
def test_random_mixed_css_presentations_match_global_oracle_for_every_n(tmp_path: Path, case_seed: int) -> None:
    hx, hz, mixed_presentation = _random_mixed_css_case(case_seed)
    n = int(hx.shape[1])
    oracle = _global_pauli_classes(hx, hz)
    weights = sorted(oracle)
    for class_count in range(1, len(weights) + 1):
        expected = weights[:class_count]
        dump = tmp_path / f"n-{class_count}.bmat"
        payload = find_automorphisms(
            _tripled(mixed_presentation),
            backend="none",
            tb=3,
            seed=case_seed,
            threads=1,
            max_exhaustive_rows=21,
            max_vectors=0,
            trials=128,
            low_weight_method="stern",
            low_weight_representation="css-split",
            low_weight_class_count=class_count,
            engine_options={"dump_vectors_path": str(dump)},
            **STAB_SMALL,
        )
        context = f"seed={case_seed}, N={class_count}"
        assert _dumped_classes(dump, n, mixed_presentation) == {w: oracle[w] for w in expected}, context
        assert payload["retained_weight_classes"] == expected, context
        assert payload["completion_exact"] is True, context
        disclosure = payload["css_split"]
        assert disclosure["global_pauli_classes"] == {str(w): len(oracle[w]) for w in expected}, context
        assert disclosure["global_pauli_certified_through"] == expected[-1], context
        assert disclosure["global_prefix_complete"] is True, context
        assert disclosure["purification"]["applied"] is True, context
        assert int(disclosure["purification"]["mixed_generator_rows"]) > 0, context


# ---------------------------------------------------------------------------
# Global prefix differential against a full-recall fake side lane
# ---------------------------------------------------------------------------


def _nullspace_basis(matrix: np.ndarray) -> np.ndarray:
    """Independent GF(2) basis of ``{v: matrix @ v == 0}``."""
    reduced = (np.asarray(matrix, dtype=np.uint8) & 1).copy()
    pivots: list[int] = []
    row = 0
    for col in range(reduced.shape[1]):
        hits = np.flatnonzero(reduced[row:, col])
        if hits.size == 0:
            continue
        chosen = row + int(hits[0])
        reduced[[row, chosen]] = reduced[[chosen, row]]
        for other in range(reduced.shape[0]):
            if other != row and reduced[other, col]:
                reduced[other] ^= reduced[row]
        pivots.append(col)
        row += 1
        if row == reduced.shape[0]:
            break
    free = [col for col in range(reduced.shape[1]) if col not in set(pivots)]
    basis = np.zeros((len(free), reduced.shape[1]), dtype=np.int8)
    for out_row, free_col in enumerate(free):
        basis[out_row, free_col] = 1
        for pivot_row, pivot_col in enumerate(pivots):
            basis[out_row, pivot_col] = reduced[pivot_row, free_col]
    assert not ((np.asarray(matrix, dtype=np.int64) @ basis.T) % 2).any()
    return basis


def _random_css_codes(count: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Seeded distinct CSS rowspaces with ``n <= 16`` and both side ranks ``<= 8``."""
    rng = np.random.default_rng(20260724)

    def full_rank(rows: int, cols: int) -> np.ndarray:
        while True:
            candidate = rng.integers(0, 2, size=(rows, cols), dtype=np.int8)
            if _gf2_rank(candidate) == rows:
                return candidate

    cases: list[tuple[np.ndarray, np.ndarray]] = []
    seen: set[tuple[int, bytes, bytes]] = set()
    while len(cases) < count:
        n = int(rng.integers(4, 17))
        rank_x = int(rng.integers(1, min(8, n - 1) + 1))
        rank_z = int(rng.integers(1, min(8, n - rank_x) + 1))
        hx = full_rank(rank_x, n)
        null_basis = _nullspace_basis(hx)
        hz = ((full_rank(rank_z, int(null_basis.shape[0])).astype(np.int64) @ null_basis) % 2).astype(np.int8)
        key = (n, np.packbits(hx, axis=1).tobytes(), np.packbits(hz, axis=1).tobytes())
        if key not in seen:
            seen.add(key)
            cases.append((hx, hz))
    return cases


# Pool index -> regime: 3 = n=8 ranks 7/1 (X-heavy); 24 = n=8 ranks 1/7 (Z-heavy
# mirror); 27 = n=16 ranks 8/8, both sides at the rank ceiling, longest ladder.
RANDOM_CSS_CODES = _random_css_codes(28)


def _recall_only_lane(calls: list[tuple[str, int]]) -> Callable[..., tuple[dict[str, object], np.ndarray]]:
    """Deterministic full-recall side lane which makes no completeness claim."""

    def run_side(matrix, *, side, seed, low_weight_class_count, weight_ceiling):
        assert low_weight_class_count == 0, "global N must never be passed to a side lane"
        assert weight_ceiling is None, "side lanes provide recall; the global ceiling owns depth"
        calls.append((str(side), int(seed)))
        words = _rowspace(np.asarray(matrix, dtype=np.int8))
        rows = words[words.any(axis=1)]
        return _lane_payload(_gf2_rank(matrix), max(1, int(rows.shape[0]))), rows

    return run_side


def _generate(hx: np.ndarray, hz: np.ndarray, class_count: int, **kwargs: object) -> tuple[dict, np.ndarray]:
    calls: list[tuple[str, int]] = []
    kwargs.setdefault("completion_rank", 20)
    payload, rows = generate_css_split_low_weight(
        hx,
        hz,
        run_side=_recall_only_lane(calls),
        seed=37,
        low_weight_class_count=int(class_count),
        pair_block_rows=64,
        **kwargs,
    )
    assert calls == [("x", 37), ("z", 38)]
    return payload, rows


def _generated_classes(rows: np.ndarray, hx: np.ndarray, hz: np.ndarray) -> dict[int, set[bytes]]:
    return _projected_classes(rows, int(hx.shape[1]), _split_symp(hx, hz))


@pytest.mark.parametrize(
    "case_index",
    [3, 24, pytest.param(27, marks=pytest.mark.medium)],
    ids=lambda value: f"{value:03d}",
)
def test_seeded_random_css_global_prefix_differential(case_index: int) -> None:
    """Every positive N agrees class-for-class with exhaustive enumeration."""
    hx, hz = RANDOM_CSS_CODES[case_index]
    oracle = _global_pauli_classes(hx, hz)
    labels = sorted(oracle)
    for class_count in range(1, len(labels) + 1):
        payload, rows = _generate(hx, hz, class_count)
        expected = labels[:class_count]
        frontier = expected[-1]
        assert payload["retained_weight_classes"] == expected
        assert payload["weight_counts"] == {str(w): len(oracle[w]) for w in expected}
        assert payload["completion_exact"] is True
        assert payload["completion_truncated"] is False
        disclosure = payload["css_split"]
        # Unit escalation stops at the first certified ceiling with N classes.
        assert int(disclosure["global_pauli_certified_through"]) == frontier
        assert disclosure["global_prefix_complete"] is True
        assert disclosure["pair_completion_exact"] is True
        assert int(disclosure["pair_completion"]["target_weight_max"]) == frontier
        assert _generated_classes(rows, hx, hz) == {w: oracle[w] for w in expected}


@pytest.mark.parametrize(
    "hx,hz,expected,factual_prefix",
    [
        (np.array([[1, 1, 0, 0]], np.int8), np.array([[0, 0, 1, 1]], np.int8), [2], True),
        (np.array([[0, 0, 0, 0, 1], [0, 1, 1, 1, 0]], np.int8), np.array([[1, 0, 0, 0, 0]], np.int8), [1, 3], False),
        (
            np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 1, 1]], np.int8),
            np.zeros((0, 5), np.int8),
            [1, 3],
            False,
        ),
    ],
)
def test_class_count_zero_keeps_exactly_the_rank_supporting_classes(
    hx: np.ndarray, hz: np.ndarray, expected: list[int], factual_prefix: bool
) -> None:
    """``N = 0`` walks complete global classes upward and keeps the rank-increasing ones."""
    oracle = _global_pauli_classes(hx, hz)
    target_rank = _gf2_rank(hx) + _gf2_rank(hz) if hz.shape[0] else _gf2_rank(hx)
    payload, rows = _generate(hx, hz, 0)
    disclosure = payload["css_split"]
    assert payload["retained_weight_classes"] == expected
    assert payload["rank_supporting_weight_classes"] == expected
    assert int(payload["rank_support_span_rank"]) == target_rank
    assert payload["completion_exact"] is True
    assert disclosure["selection_policy"] == "rank-supporting"
    assert int(disclosure["global_pauli_certified_through"]) == max(expected)
    assert disclosure["global_prefix_complete"] is factual_prefix
    assert disclosure["pair_completion_exact"] is True
    emitted = _generated_classes(rows, hx, hz)
    assert emitted == {weight: oracle[weight] for weight in expected}
    assert _gf2_rank(np.vstack([np.frombuffer(r, np.int8) for c in emitted.values() for r in c])) == target_rank


def test_full_group_certificate_may_extend_past_the_deepest_retained_class() -> None:
    hx, hz = np.array([[1, 0, 0]], np.int8), np.array([[0, 1, 0]], np.int8)
    payload, rows = _generate(hx, hz, 3)
    disclosure = payload["css_split"]
    assert payload["retained_weight_classes"] == [1, 2]
    assert disclosure["global_pauli_frontier_weight"] == 2
    assert disclosure["global_pauli_certified_through"] == 3
    assert (disclosure["requested_class_count"], disclosure["delivered_class_count"]) == (3, 2)
    assert _generated_classes(rows, hx, hz) == _global_pauli_classes(hx, hz)


def _without_host_fields(value: object) -> object:
    """Drop wall-clock and host-memory-derived fields (the default memory cap follows free RAM)."""
    if isinstance(value, dict):
        return {k: _without_host_fields(v) for k, v in value.items() if "time" not in str(k) and "memory" not in str(k)}
    if isinstance(value, list):
        return [_without_host_fields(v) for v in value]
    return value


def test_seeded_output_and_class_disclosure_are_deterministic() -> None:
    first_payload, first_rows = _generate(OVERLAP_HX, OVERLAP_HZ, 2)
    second_payload, second_rows = _generate(OVERLAP_HX, OVERLAP_HZ, 2)
    assert np.array_equal(first_rows, second_rows)
    for key in ("retained_weight_classes", "weight_counts", "completion_exact"):
        assert first_payload[key] == second_payload[key], key
    first, second = first_payload["css_split"], second_payload["css_split"]
    for key in (
        "global_pauli_frontier_weight",
        "global_pauli_certified_through",
        "global_pauli_classes",
        "global_prefix_complete",
        "pair_completion_exact",
        "selection_policy",
        "escalation",
        "depth_extensions",
    ):
        assert _without_host_fields(first[key]) == _without_host_fields(second[key]), key


def test_incremental_extension_uses_full_widened_sets_and_respects_boundaries() -> None:
    """At B=6 the witness adds no side rows, but pairs of rows from the previous ceiling add class 6."""
    oracle = _global_pauli_classes(OVERLAP_HX, OVERLAP_HZ)
    payload, rows = _generate(OVERLAP_HX, OVERLAP_HZ, 2)
    disclosure = payload["css_split"]
    escalation = disclosure["escalation"]
    steps = escalation["steps"]
    assert (escalation["initial_ceiling"], escalation["termination_cap"], escalation["growth"]) == (4, 8, "unit")
    assert escalation["stop_reason"] == "requested-global-classes"
    assert [int(step["ceiling"]) for step in steps] == list(range(1, 7))
    x_words, z_words = _rowspace(OVERLAP_HX), _rowspace(OVERLAP_HZ)
    for step in steps:
        ceiling = int(step["ceiling"])
        assert int(step["previous_ceiling"]) == ceiling - 1
        assert step["side_strata_certified"] is True
        assert int(step["new_side_rows_x"]) == int((x_words.sum(axis=1) == ceiling).sum())
        assert int(step["new_side_rows_z"]) == int((z_words.sum(axis=1) == ceiling).sum())
        assert int(step["global_class_rows"]) == len(oracle.get(ceiling, set()))
    rounds = disclosure["pair_completion"]["incremental_rounds"]
    assert [int(round_["ceiling"]) for round_ in rounds] == [4, 5, 6]
    assert all(round_["target_weight_min"] == round_["target_weight_max"] == round_["ceiling"] for round_ in rounds)
    assert int(rounds[-1]["survivors"]) == len(oracle[6]) == 4
    assert _generated_classes(rows, OVERLAP_HX, OVERLAP_HZ) == {4: oracle[4], 6: oracle[6]}


def test_negative_css_split_class_count_is_rejected() -> None:
    side = np.array([[1, 1]], dtype=np.int8)
    with pytest.raises(ValueError, match=r"low_weight_class_count must be non-negative"):
        _generate(side, side, -3)


# ---------------------------------------------------------------------------
# V6: an uncertifiable prefix never claims exactness; guards fail closed
# ---------------------------------------------------------------------------


def test_uncertifiable_prefix_degrades_without_any_v6_exactness_claim() -> None:
    """Full recall may look saturated, but rank-limited completion proves nothing."""
    oracle = _global_pauli_classes(OVERLAP_HX, OVERLAP_HZ)
    payload, rows = _generate(OVERLAP_HX, OVERLAP_HZ, 2, completion_rank=1, completion_combination_limit=0)
    disclosure = payload["css_split"]
    assert payload["completion_exact"] is False
    assert int(disclosure["global_pauli_certified_through"]) == 0
    assert disclosure["escalation"]["stop_reason"] == "certification-unavailable"
    assert _true_exactness_claims(disclosure) == []
    # The fake lane recalled the full group, so the best-effort rows happen to
    # match the oracle; recall is still not a proof.
    assert _generated_classes(rows, OVERLAP_HX, OVERLAP_HZ) == {4: oracle[4], 6: oracle[6]}


def test_no_false_exactness_on_uncertifiable_prefix() -> None:
    """Real lane: side rank above the completion rank limit -> the feed is labeled partial."""
    payload = _run(_qpcm(*_qgpu("88_8_10")))
    disclosure = payload["css_split"]
    assert int(disclosure["global_pauli_certified_through"]) == 0
    assert bool(payload.get("completion_exact")) is False
    for key in ("global_prefix_complete", "side_prefix_complete_x", "side_prefix_complete_z", "pair_completion_exact"):
        assert disclosure[key] is False, key
    # A materialized join may be untruncated, but no exactness claim survives an uncertified side prefix.
    assert disclosure["pair_completion"]["exact"] is False


def test_degrade_join_guard_discloses_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    """A best-effort resource fallback must never conceal a truncated join."""
    monkeypatch.setattr("autkit.low_weight.css_split.CSS_SPLIT_PAIR_MAX_CANDIDATES", 0)
    payload, rows = _generate(OVERLAP_HX, OVERLAP_HZ, 2, completion_rank=1, completion_combination_limit=0)
    pair = payload["css_split"]["pair_completion"]
    assert rows.shape[0] > 0
    assert payload["completion_exact"] is False
    assert payload["completion_truncated"] is True
    assert pair["truncated"] is True and pair["materialized_join_untruncated"] is False
    assert _true_exactness_claims(payload["css_split"]) == []


def test_exact_generation_propagates_output_cap_without_partial_class() -> None:
    """A certified path fails atomically instead of returning a class prefix."""
    with pytest.raises(CssSplitOutputLimitError, match="never silently split") as excinfo:
        _generate(OVERLAP_HX, OVERLAP_HZ, 2, pair_output_byte_cap=1)
    assert excinfo.value.report["output_materialization_cap_hit"] is True
    assert excinfo.value.report["exact"] is False


def test_degrade_rank_selection_precedes_mixed_materialization(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fallback spends pair budget only on the selected rank frontier."""
    hx = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.int8)
    hz = np.array([[0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.int8)
    monkeypatch.setattr("autkit.low_weight.css_split.CSS_SPLIT_PAIR_MAX_CANDIDATES", 4)
    payload, rows = _generate(hx, hz, 0, completion_rank=1, completion_combination_limit=0)
    disclosure = payload["css_split"]
    pair = disclosure["pair_completion"]
    assert payload["retained_weight_classes"] == [1]
    assert payload["rows_v"] == rows.shape[0] == 4
    assert payload["completion_exact"] is False and payload["completion_truncated"] is False
    assert (disclosure["pure_rows_x"], disclosure["pure_rows_z"], disclosure["mixed_rows"]) == (2, 2, 0)
    assert pair["target_weights"] == [1]
    assert (pair["candidates"], pair["survivors"], pair["truncated"]) == (4, 0, False)
    assert _true_exactness_claims(disclosure) == []


def test_asymmetric_certificate_failure_keeps_certified_peer_rows() -> None:
    """Best-effort fallback preserves useful rows from both sides of the step."""
    hx = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.int8)
    hz = np.array([[0, 0, 1]], dtype=np.int8)

    def empty_lane(matrix: np.ndarray, **_kwargs: object) -> tuple[dict[str, object], np.ndarray]:
        return _lane_payload(_gf2_rank(matrix)), np.zeros((0, int(matrix.shape[1])), dtype=np.int8)

    payload, rows = generate_css_split_low_weight(
        hx,
        hz,
        run_side=empty_lane,
        seed=SEED,
        low_weight_class_count=1,
        completion_rank=1,
        completion_combination_limit=0,
    )
    assert np.array_equal(rows, np.array([[0, 0, 0, 0, 0, 1, 0, 0, 1]], dtype=np.int8))
    assert payload["css_split"]["global_pauli_classes"] == {"1": 1}
    assert payload["completion_exact"] is False
    assert _true_exactness_claims(payload["css_split"]) == []


def test_css_split_memory_guard_refuses_before_stratum_enumerator_and_clears_proof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    side_basis = np.zeros((20, 100), dtype=np.int8)
    for index in range(20):
        side_basis[index, 5 * index : 5 * index + 5] = 1
    entered_weights: list[set[int]] = []
    original = low_weight_common_finalization._completion_rows_for_pivot_subsets

    def tracked(basis: np.ndarray, requested: set[int], **kwargs: object) -> list[np.ndarray]:
        entered_weights.append(set(requested))
        return original(basis, requested, **kwargs)

    monkeypatch.setattr(low_weight_common_finalization, "_completion_rows_for_pivot_subsets", tracked)

    def empty_lane(matrix: np.ndarray, **_kwargs: object) -> tuple[dict[str, object], np.ndarray]:
        return _lane_payload(20), np.zeros((0, int(matrix.shape[1])), dtype=np.int8)

    payload, rows = generate_css_split_low_weight(
        side_basis,
        side_basis,
        run_side=empty_lane,
        seed=SEED,
        low_weight_class_count=1,
        completion_rank=20,
        memory_budget_mb=1,
    )
    assert rows.shape == (0, 300)
    assert entered_weights == [{1}, {1}, {2}, {2}]  # weight 3 refused before the enumerator
    assert payload["completion_exact"] is False
    assert payload["completion_memory_budget_bytes"] == 1 << 20
    assert payload["completion_memory_limited"] is True
    disclosure = payload["css_split"]
    assert disclosure["global_pauli_certified_through"] == 0
    assert disclosure["escalation"]["certification_failure"] == {"weight": 3, "sides": ["x", "z"]}
    assert _true_exactness_claims(disclosure) == []
    for side in ("x", "z"):
        stratum = disclosure["depth_extensions"][side]["strata"][2]
        assert stratum["weight"] == 3
        assert stratum["completion_mode"] == "skipped-memory-budget"
        assert int(stratum["completion_peak_bytes_estimate"]) > 1 << 20


def test_positive_memory_budget_reaches_css_completion() -> None:
    payload = _run(
        _qpcm(C422, C422),
        stab={},
        trials=4,
        low_weight_method="random-ge",
        low_weight_class_count=1,
        memory_budget_mb=2,
    )
    assert payload["completion_memory_budget_bytes"] == 2 << 20
    assert payload["completion_memory_budget_source"] == "memory_budget_mb"
    assert payload["completion_memory_budget_defaulted"] is False


@pytest.mark.parametrize("invalid_budget", [-1, True, 1.5])
def test_css_split_rejects_invalid_memory_budget_before_lane_dispatch(invalid_budget: object) -> None:
    def forbidden_lane(*_args: object, **_kwargs: object) -> tuple[dict[str, object], np.ndarray]:
        raise AssertionError("invalid completion budget must fail before lane dispatch")

    with pytest.raises(ValueError, match="memory_budget_mb must be"):
        generate_css_split_low_weight(
            _EYE1,
            _EYE1,
            run_side=forbidden_lane,
            seed=SEED,
            low_weight_class_count=1,
            memory_budget_mb=invalid_budget,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Side-lane evidence: no hidden budget, zero-rank proof, rank cross-check
# ---------------------------------------------------------------------------


def test_css_split_never_spends_a_hidden_second_lane_budget() -> None:
    calls: list[tuple[str, int | None]] = []

    def run_side(matrix, *, side, seed, low_weight_class_count, weight_ceiling):
        del matrix, seed, low_weight_class_count
        calls.append((side, weight_ceiling))
        return _lane_payload(2, 3), np.array([[1, 1]] if side == "z" else [[1, 0]], dtype=np.int8)

    payload, _rows = generate_css_split_low_weight(
        _EYE2, _EYE2, run_side=run_side, seed=SEED, low_weight_class_count=1, completion_rank=0
    )
    assert calls == [("x", None), ("z", None)]


def test_zero_rank_side_discloses_proven_nonapplication() -> None:
    """A zero side spends no budget, and its rank claim is checked against the matrix."""

    def run_side(matrix, **_kwargs):
        rank = _gf2_rank(matrix)
        if rank == 0:
            return {"completion_exact": False, "input_rank": 0}, np.zeros((0, matrix.shape[1]), dtype=np.int8)
        return _lane_payload(rank, 3), np.array([[1, 1]], dtype=np.int8)

    zero_side, other_side = np.zeros((1, 2), dtype=np.int8), np.array([[1, 1]], dtype=np.int8)
    payload, _rows = generate_css_split_low_weight(
        zero_side, other_side, run_side=run_side, seed=SEED, low_weight_class_count=1, completion_rank=0
    )
    zero = payload["css_split"]["sides"]["x"]
    assert zero["search_applied"] is False
    assert zero["nonapplication_reason"] == zero["stop_reason"] == "zero-rank"
    assert zero["applied_budget"] is None
    assert zero["evaluations"] == 0

    def lying_side(matrix, **kwargs):
        lane, rows = run_side(matrix, **kwargs)
        if not np.asarray(matrix).any():
            lane["input_rank"] = 1
        return lane, rows

    with pytest.raises(ValueError, match="actual side rowspace"):
        generate_css_split_low_weight(
            zero_side, other_side, run_side=lying_side, seed=SEED, low_weight_class_count=1, completion_rank=0
        )


@pytest.mark.parametrize(
    "rank_key,rank", [("input_rank", 1), ("rows_basis", 1), ("input_rank", 7), ("rows_basis", 7), (None, 0)]
)
def test_side_rank_claim_is_cross_checked_under_either_spelling(rank_key: str | None, rank: int) -> None:
    """The rank check catches a side runner searching a different matrix; it is never relaxed."""
    hx = np.array([[1, 1, 0, 0]], dtype=np.int8)
    hz = np.array([[0, 0, 1, 1]], dtype=np.int8)

    def run_side(matrix, **_kwargs):
        payload = _lane_payload(0)
        del payload["input_rank"]
        if rank_key is not None:
            payload[rank_key] = rank
        return payload, np.asarray(matrix, dtype=np.int8)

    def generate():
        return generate_css_split_low_weight(
            hx, hz, run_side=run_side, seed=SEED, low_weight_class_count=1, completion_rank=0
        )

    if rank_key is not None and rank == 1:
        payload, rows = generate()
        assert payload["css_split"]["sides"]["x"]["input_rank"] == 1
        assert rows.shape[1] == 12
    else:
        with pytest.raises(ValueError, match="actual side rowspace"):
            generate()


# ---------------------------------------------------------------------------
# Generation through the public entry point
# ---------------------------------------------------------------------------


def test_generation_disclosure_and_flag_off_identity(tmp_path: Path) -> None:
    tripled = _qpcm(C422, C422)
    # Below the enumeration threshold every lane would enumerate; this pins the Stern sides.
    off = _run(tripled, None, dump=tmp_path / "off.bmat", max_exhaustive_rows=0)
    on = _run(tripled, dump=tmp_path / "on.bmat", max_exhaustive_rows=0)
    # Flag-off payload carries no css-split traces and matches the direct search.
    assert off.get("lw_search_representation") == "tripled"
    assert "css_split" not in off
    _, direct_rows = run_stern_low_weight(tripled, tb=3, seed=SEED, threads=1, low_weight_class_count=0, **STAB)
    assert _row_set(read_native_matrix(str(tmp_path / "off.bmat"))) == _row_set(direct_rows)

    assert on.get("lw_search_representation") == "css-split"
    assert on.get("lw_rows_lifted_to_tripled") is True
    disclosure = on["css_split"]
    assert disclosure["scheduling"] == "sequential-hx-then-hz"
    assert (disclosure["sides"]["x"]["seed"], disclosure["sides"]["z"]["seed"]) == (SEED, SEED + 1)
    for side in ("x", "z"):
        side_disclosure = disclosure["sides"][side]
        evidence = side_disclosure["engine_evidence"]
        assert side_disclosure["search_applied"] is True
        assert side_disclosure["evaluations"] == evidence["low_weight_trials_done"]
        assert side_disclosure["applied_budget"]["trials_cap"] == evidence["native_params"]["iterCount"]
    assert disclosure["mixed_rows"] == 1
    assert disclosure["global_prefix_complete"] is True and disclosure["pair_completion_exact"] is True
    assert bool(on.get("completion_exact")) is True
    # The assembled 4-2-2 feed is the complete weight-4 class: X + Z + Y on 1111.
    on_rows = read_native_matrix(str(tmp_path / "on.bmat"))
    assert on_rows.shape == (3, 12)
    _assert_rows_reduce_to_zero(tripled, on_rows)


@pytest.mark.parametrize("name", ["steane-mixed", "steane-scrambled"])
def test_flag_off_identity_on_mixed_and_scrambled_presentations(tmp_path: Path, name: str) -> None:
    """Without the flag a non-split presentation is searched as-is: no traces, identical rows."""
    if name == "steane-mixed":
        symp = _invertible_mix(_split_symp(STEANE, STEANE), np.random.default_rng(11))
    else:
        symp = _scramble(_split_symp(STEANE, STEANE), seed=71)[0]
    tripled = _tripled(symp)
    dump = tmp_path / "off.bmat"
    payload = _run(tripled, None, dump=dump, low_weight_class_count=0, tmp_dir=str(tmp_path))
    assert payload.get("lw_search_representation") == "tripled"
    assert "css_split" not in payload and "lc_css_split" not in payload
    _, direct_rows = run_stern_low_weight(tripled, tb=3, seed=SEED, threads=1, low_weight_class_count=0, **STAB)
    assert _row_set(read_native_matrix(str(dump))) == _row_set(direct_rows)


def test_css_store_append_downgrades_returned_and_persisted_disclosure(tmp_path: Path) -> None:
    """A novel valid row from another class voids the generated certificate."""
    novel_mixed = _tripled(np.array([[1, 0, 0, 1]], dtype=np.int8))
    store = tmp_path / "css-append.cw.npz"
    save_low_weight_codewords(store, novel_mixed, storage="packed")
    payload = _run(
        _qpcm(DISJOINT_HX, DISJOINT_HZ),
        stab=STAB_SMALL,
        low_weight_class_count=1,
        store_out=store,
        engine_options={"store_append": True, "store_format": "packed"},
    )
    metadata, stored_rows = load_low_weight_codewords(store)
    persisted = metadata["payload"]
    assert stored_rows.shape[0] == 3
    assert novel_mixed[0].tobytes() in {np.ascontiguousarray(row, dtype=np.int8).tobytes() for row in stored_rows}
    for owner in (payload, persisted):
        assert owner["completion_exact"] is False
        assert owner["rows_v"] == 3
        assert owner["weight_counts"] == {"1": 2, "2": 1}
        assert owner["hamming_weight_counts"] == {"2": 2, "4": 1}
        assert owner["css_split"]["global_pauli_certified_through"] == 0
        assert _true_exactness_claims(owner["css_split"]) == []
    for key in ("rows_v", "weight_counts", "tb_weight_counts", "low_weight_output_weight_counts", "css_split"):
        assert payload[key] == persisted[key], key


def test_codeword_store_stays_tripled_css_split(tmp_path: Path) -> None:
    tripled = _qpcm(STEANE, STEANE)
    store = tmp_path / "rows.cw.npz"
    payload = _run(tripled, store_out=str(store))
    assert payload.get("lw_rows_lifted_to_tripled") is True
    meta, rows = load_low_weight_codewords(str(store))
    assert int(meta["cols"]) == int(rows.shape[1]) == int(tripled.shape[1])
    assert rows.shape[0] == 21  # 7 X + 7 Z + 7 Y rows of the Steane w=4 class
    _assert_rows_reduce_to_zero(tripled, rows)


@pytest.mark.parametrize("timeout_sec", (1e-9, 1e-6))
def test_random_ge_css_split_tiny_deadline_publishes_a_truncated_result(timeout_sec: float) -> None:
    """A cut-off side is truncated evidence, never completed CSS evidence."""
    rank = 32
    hx = np.hstack([np.eye(rank, dtype=np.int8), np.zeros((rank, rank), dtype=np.int8)])
    hz = np.hstack([np.zeros((rank, rank), dtype=np.int8), np.eye(rank, dtype=np.int8)])
    tripled = _qpcm(hx, hz)
    payload = _run(
        tripled,
        stab={"stab_trials": 1, "stab_target": 0},
        progress=False,
        low_weight_method="random-ge",
        low_weight_class_count=1,
        max_exhaustive_rows=0,
        trials=2_000_000_000,
        low_weight_timeout_sec=timeout_sec,
        max_vectors=0,
        engine_options={"memory_guard_rows": 0},
        memory_budget_mb=512,
    )
    assert payload["status"] == "ok"
    assert payload["low_weight_timeout_status"] == "search-cutoff"
    assert payload["low_weight_stop_reason"] == "timeout"
    assert payload["result_truncated"] is True
    assert payload["low_weight_class_complete"] is False
    assert payload.get("completion_exact") is not True
    assert payload["cols"] == tripled.shape[1]
    # One budget covers both sides: neither side is given more than the total.
    for side in ("x", "z"):
        assert payload["css_split"]["sides"][side]["applied_budget"]["timeout_sec"] <= max(timeout_sec, 1e-9)


def test_random_ge_side_that_proves_its_rowspace_exhaustively_is_disclosed() -> None:
    """A side below the exhaustive cap returns a proof (zero trials, empty stop reason), not a refusal."""
    payload = _run(_qpcm(C422, C422), stab={}, trials=64, low_weight_method="random-ge", low_weight_class_count=0)
    assert payload["status"] == "ok"
    for side in ("x", "z"):
        side_disclosure = payload["css_split"]["sides"][side]
        evidence = side_disclosure["engine_evidence"]
        assert evidence["completion_mode"] == "exhaustive-rowspace"
        assert evidence["completion_exact"] is True
        assert evidence["low_weight_trials_done"] == 0
        assert side_disclosure["search_applied"] is True
        assert "nonapplication_reason" not in side_disclosure
        assert side_disclosure["stop_reason"] == "exhaustive-rowspace"
        assert side_disclosure["evaluation_counter"] == "low_weight_trials_done"
        assert side_disclosure["applied_budget"]["trials_cap"] == 64
    assert bool(payload["css_split"]["global_prefix_complete"]) is True


def test_classical_codes_flag_off_identity_and_css_split_raise() -> None:
    """Classical tb=1: the simplex [7,3,4] has 7 words of weight 4, Golay [24,12,8] has 759 of weight 8."""
    hamming = np.array([[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]], dtype=np.int8)
    for name, matrix, min_weight, rows_v in (
        ("simplex_7_3_4", hamming, 4, 7),
        ("golay_24_12_8", golay24(), 8, 759),
    ):
        common = dict(backend="none", tb=1, seed=SEED, low_weight_method="stern")
        payload = find_automorphisms(matrix, threads=1, trials=400, low_weight_class_count=1, **common)
        assert int(payload.get("min_weight", -1)) == min_weight, name
        assert int(payload.get("rows_v", -1)) == rows_v, name
        assert bool(payload.get("completion_exact")) is True, name
        assert payload.get("lw_search_representation") == "flat", name
        assert "css_split" not in payload, name
        with pytest.raises(ValueError, match="applies to kind='css' or 'qpcm'"):
            find_automorphisms(matrix, low_weight_representation="css-split", **common)


@pytest.mark.medium
@pytest.mark.parametrize("name", ["qgpu88", "bb72"])
def test_row_set_equality_vs_tripled(tmp_path: Path, name: str) -> None:
    """Assembled css-split rows equal the tripled-search rows (complete classes)."""
    hx, hz = {"qgpu88": lambda: _qgpu("88_8_10"), "bb72": lambda: _bb(6, 6)}[name]()
    tripled = _qpcm(hx, hz)
    _, rows_tripled = run_stern_low_weight(tripled, tb=3, seed=SEED, threads=1, low_weight_class_count=0, **STAB)
    dump = tmp_path / "css.bmat"
    _run(tripled, dump=dump)
    assert _row_set(read_native_matrix(str(dump))) == _row_set(rows_tripled), name


# ---------------------------------------------------------------------------
# The MANDATORY Y-mixing gate and exact order gates
# ---------------------------------------------------------------------------


def _pure_union_feed(hx: np.ndarray, hz: np.ndarray) -> np.ndarray:
    """Pure-only union of the two classical frontier searches (NO pair rows)."""
    _, x_rows = run_stern_low_weight(hx, tb=1, seed=SEED, threads=1, low_weight_class_count=0, **STAB)
    _, z_rows = run_stern_low_weight(hz, tb=1, seed=SEED + 1, threads=1, low_weight_class_count=0, **STAB)
    x_rows, z_rows = np.atleast_2d(x_rows.astype(np.int8)), np.atleast_2d(z_rows.astype(np.int8))
    return np.vstack(
        [np.hstack([x_rows, np.zeros_like(x_rows), x_rows]), np.hstack([np.zeros_like(z_rows), z_rows, z_rows])]
    ).astype(np.int8)


@needs_native
@pytest.mark.parametrize(
    "name,hx,order,pure_only_order,mixed", [("c422", C422, 144, 48, 1), ("steane", STEANE, 1008, 336, 7)]
)
def test_y_mixing_gate_and_refutation_lock(
    tmp_path: Path, name: str, hx: np.ndarray, order: int, pure_only_order: int, mixed: int
) -> None:
    """Order equality WITH pair completion on both methods; pure-union-only WOULD lose a factor 3."""
    symp = _split_symp(hx, hx)
    for method in ("stern", "random-ge"):
        got_order, payload = _native_order(symp, "css-split", tmp_path / method, method=method)
        assert got_order == order, (name, method)
        assert payload.get("lw_search_representation") == "css-split"
        disclosure = payload["css_split"]
        assert disclosure["mixed_rows"] == mixed, (name, method)
        assert disclosure["global_prefix_complete"] is True
        assert disclosure["pair_completion_exact"] is True

    # THE REFUTATION LOCK: the same reference semantics (tb=3, add_b=True,
    # desauto) fed the pure-only union collapse to the type-preserving subgroup.
    control = _find_automorphisms_impl(
        _qpcm(hx, hx),
        vectors=_pure_union_feed(hx, hx),
        backend="desauto",
        tmp_dir=str(tmp_path),
        seed=SEED,
        threads=1,
        tb=3,
        add_b=True,
        low_weight_method="external",
        max_generators=-1,
    )
    assert str(control.get("order")) == str(pure_only_order), name
    assert control.get("order_matches_backend_reported_order") is True
    assert str(control.get("order_from_returned_generators")) == str(pure_only_order)


@pytest.mark.medium
@needs_native
def test_qgpu_order_gate(tmp_path: Path) -> None:
    """QGPU-24 = 384 with the 30 X + 30 Z + 6 mixed minimum class; QGPU-88 = 44."""
    for label, order, expected_mixed, expected_rows in (("24_8_3", 384, 6, 66), ("88_8_10", 44, 0, 88)):
        got_order, payload = _native_order(_split_symp(*_qgpu(label)), "css-split", tmp_path / label)
        assert got_order == order, label
        assert payload["css_split"]["mixed_rows"] == expected_mixed, label
        assert payload["css_split"]["assembled_rows"] == expected_rows, label


@needs_native
@pytest.mark.parametrize("name,order", [("steane", 1008), pytest.param("qgpu24", 384, marks=pytest.mark.medium)])
def test_purified_order_and_row_set_gates(tmp_path: Path, name: str, order: int) -> None:
    """Split == purified-mixed == symplectic-on-mixed orders; split and purified feeds are identical."""
    symp = _split_symp(STEANE, STEANE) if name == "steane" else _split_symp(*_qgpu("24_8_3"))
    mixed = _invertible_mix(symp, np.random.default_rng(11))
    assert _mixed_row_count(mixed) > 0
    order_split, _ = _native_order(symp, "css-split", tmp_path / "split")
    order_purified, payload_purified = _native_order(mixed, "css-split", tmp_path / "purified")
    order_symplectic, _ = _native_order(mixed, "symplectic", tmp_path / "symp")
    assert order_split == order_purified == order_symplectic == order, name
    assert payload_purified["css_split"]["purification"]["applied"] is True

    rows: list[set[bytes]] = []
    for tag, matrix in (("split", symp), ("purified", mixed)):
        dump = tmp_path / f"rows_{tag}.bmat"
        _run(_tripled(matrix), dump=dump, low_weight_class_count=0, tmp_dir=str(tmp_path))
        rows.append(_row_set(read_native_matrix(str(dump))))
    assert rows[0] == rows[1], name


@pytest.mark.medium
@needs_native
def test_five_qubit_css_split_raises(tmp_path: Path) -> None:
    """[[5,1,3]] is not CSS: css-split raises (its tripled/symplectic order is checked with the representations)."""
    tripled = lift_symplectic_rows_to_tripled(_five_qubit_code())
    kwargs = dict(
        backend="desauto",
        seed=SEED,
        tb=3,
        add_b=True,
        low_weight_class_count=0,
        low_weight_method="stern",
        trials=400,
        threads=1,
    )
    with pytest.raises(RepresentationNotApplicableError, match=r"defect r = 4"):
        find_automorphisms(tripled, tmp_dir=str(tmp_path / "css"), low_weight_representation="css-split", **kwargs)


def _lc_scrambled_steane() -> np.ndarray:
    """Fixed LC scramble + cross-side row mixing with no pure group element in the supplied frame."""
    mapped = _axis_apply_oracle(_split_symp(STEANE, STEANE), np.array([1, 2, 3, 4, 5, 1, 2], dtype=np.uint8))
    transform = np.eye(mapped.shape[0], dtype=np.int8)
    transform[0, 3] = transform[1, 4] = transform[2, 5] = 1
    mixed = ((transform @ mapped) & 1).astype(np.int8)
    words = _rowspace(mixed)
    assert not np.any(words.any(axis=1) & (words[:, :7].any(axis=1) ^ words[:, 7:].any(axis=1)))
    return mixed


@pytest.mark.medium
@needs_native
@pytest.mark.parametrize("representation", ["css-split", "lc-css-split"])
@pytest.mark.parametrize("class_count", [1, 2])
def test_steane_exact_order_matches_symplectic(tmp_path: Path, representation: str, class_count: int) -> None:
    """Steane = 1008 for every class prefix, on the split and on an LC-scrambled presentation."""
    symplectic = _split_symp(STEANE, STEANE) if representation == "css-split" else _lc_scrambled_steane()
    histogram: dict[int, int] = {}
    for row in _rowspace(symplectic):
        if weight := _pauli_weight(row, 7):
            histogram[weight] = histogram.get(weight, 0) + 1
    assert histogram == {4: 21, 6: 42}
    expected = sorted(histogram)[:class_count]
    payloads = {}
    for rep in (representation, "symplectic"):
        payloads[rep] = find_automorphisms(
            _tripled(symplectic),
            backend="desauto",
            tmp_dir=str(tmp_path / rep),
            seed=SEED,
            # The representation's own search, with Stern completing each side's classes: an exact backend
            # fed by a code within max_exhaustive_rows reads the whole rowspace instead.
            max_exhaustive_rows=0,
            low_weight_params={"autkitCompleteRank": 21},
            max_vectors=0,
            trials=256,
            threads=1,
            tb=3,
            add_b=True,
            low_weight_method="stern",
            low_weight_representation=rep,
            low_weight_class_count=class_count,
            **STAB_SMALL,
        )
        assert payloads[rep]["status"] == "ok"
    split_payload = payloads[representation]
    assert int(split_payload["order"]) == int(payloads["symplectic"]["order"]) == 1008
    assert split_payload["retained_weight_classes"] == expected
    assert split_payload["css_split"]["global_pauli_classes"] == {str(w): histogram[w] for w in expected}
    assert split_payload["completion_exact"] is True
    if representation == "lc-css-split":
        assert split_payload["lc_css_split"]["verified"] is True


@needs_native
@pytest.mark.parametrize("class_count", [1, 3])
def test_exact_backend_outer_fields_preserve_precomputed_css_semantics(tmp_path: Path, class_count: int) -> None:
    """Exact recursion must not overwrite the generated CSS feed semantics."""
    oracle = _global_pauli_classes(DISJOINT_HX, DISJOINT_HZ)
    expected = sorted(oracle)[:class_count]
    payload = find_automorphisms(
        _qpcm(DISJOINT_HX, DISJOINT_HZ),
        backend="desauto",
        tmp_dir=str(tmp_path),
        tb=3,
        seed=SEED,
        threads=1,
        low_weight_method="stern",
        low_weight_representation="css-split",
        low_weight_class_count=class_count,
        **STAB_SMALL,
    )
    assert "precomputed_low_weight" not in payload  # one copy: the generated fields are top-level
    assert payload["retained_weight_classes"] == expected
    assert payload["weight_counts"] == {str(w): len(oracle[w]) for w in expected}
    assert payload["completion_exact"] is True


# ---------------------------------------------------------------------------
# LC-CSS: detection, generation and end-to-end gates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,scramble_seed,harvest",
    [
        ("422", 11, None),
        ("steane", 31, None),
        ("qgpu24", 33, None),
        ("bb72", 61, "stern-tb2-probe"),  # rank 60 > enumeration limit
    ],
)
def test_detection_recovers_scrambled_witnesses(name: str, scramble_seed: int, harvest: str | None) -> None:
    symp = {
        "422": lambda: _split_symp(C422, C422),
        "steane": lambda: _split_symp(STEANE, STEANE),
        "qgpu24": lambda: _split_symp(*_qgpu("24_8_3")),
        "bb72": lambda: _split_symp(*_bb(6, 6)),
    }[name]()
    scrambled, _ = _scramble(symp, seed=scramble_seed)
    detection = detect_lc_css_axis_maps(scrambled, seed=SEED)
    assert detection.found, detection.stats
    _assert_exactly_css(scrambled, detection.map_ids, _gf2_rank(symp))
    assert detection.stats["defect_best"] == 0
    assert int(detection.stats["exact_evals"]) <= int(detection.stats["budget"]["max_exact_evals"])
    if harvest is not None:
        assert detection.stats["harvest"] == harvest


@pytest.mark.parametrize("name", ["steane", "qgpu24-row-mixed"])
def test_css_input_resolves_in_the_identity_frame_with_one_evaluation(name: str) -> None:
    """A CSS-decomposable rowspace (row mixing alone included) resolves in the identity frame."""
    if name == "steane":
        symp = _split_symp(STEANE, STEANE)
        matrix = symp
    else:
        symp = _split_symp(*_qgpu("24_8_3"))
        matrix = _invertible_mix(symp, np.random.default_rng(5))
        assert _mixed_row_count(matrix) > 0
    detection = detect_lc_css_axis_maps(matrix, seed=SEED)
    assert detection.found
    assert detection.stats["harvest"] == "identity-frame"
    assert detection.stats["exact_evals"] == 1
    assert np.all(np.asarray(detection.map_ids) == 0)
    _assert_exactly_css(matrix, detection.map_ids, _gf2_rank(symp))


def test_generator_pool_recovers_pure_generator_bb_scramble() -> None:
    symp = _split_symp(*_bb(6, 6))
    rng = np.random.default_rng(61)
    scrambled = apply_axis_maps(symp, rng.integers(0, 6, size=symp.shape[1] // 2, dtype=np.uint8))
    detection = detect_lc_css_axis_maps(scrambled, seed=SEED)
    assert detection.found, detection.stats
    assert detection.stats["harvest"] == "generator-rows"
    assert detection.stats["generator_pool"]["exact_evals"] == 1
    _assert_exactly_css(scrambled, detection.map_ids, _gf2_rank(symp))


def test_row_basis_changes_do_not_change_the_verdict() -> None:
    """A different generating set of the SAME rowspace must still be found."""
    scrambled = _scrambled_steane()
    rng = np.random.default_rng(808)
    for _ in range(4):
        rebased = _invertible_mix(scrambled, rng)
        detection = detect_lc_css_axis_maps(rebased, seed=SEED)
        assert detection.found, detection.stats
        _assert_exactly_css(rebased, detection.map_ids, 6)


def test_empty_rowspace_is_a_proof_not_a_heuristic_hit() -> None:
    detection = detect_lc_css_axis_maps(np.zeros((2, 8), dtype=np.int8), seed=SEED)
    assert detection.found
    assert detection.stats["exact_evals"] == 0
    assert detection.stats["s"] == 0


def test_five_qubit_exhaustive_negative_lock_and_miss_error() -> None:
    """[[5,1,3]] is provably NOT LC-CSS: over all 6^5 axis assignments max (a + b) = 2 < s = 4."""
    symp = _five_qubit_code()
    basis = gf2_rref_rows(symp)
    best = max(
        sum(css_rowspace_decompose(apply_axis_maps(basis, np.asarray(combo, dtype=np.uint8)))[3:])
        for combo in itertools.product(range(6), repeat=5)
    )
    assert basis.shape[0] == 4 and best == 2

    detection = detect_lc_css_axis_maps(symp, seed=SEED)
    assert detection.found is False
    reason = str(detection.stats["miss_reason"])
    assert reason.startswith(LC_CSS_MISS_PREFIX)
    assert "upper bound" in reason
    assert "NOT a certificate that the code is outside the LC-CSS class" in reason
    assert int(detection.stats["defect_best"]) >= 2

    with pytest.raises(RepresentationNotApplicableError) as excinfo:
        _run(_tripled(symp), "lc-css-split")
    message = str(excinfo.value)
    assert "lc-css-split" in message and "NOT a certificate" in message
    assert "'symplectic'" in message and "upper bound" in message


def _generate_lc_rows(tripled_qpcm: np.ndarray, tmp_path: Path, tag: str) -> tuple[np.ndarray, dict[str, object]]:
    dump = tmp_path / f"{tag}.bmat"
    payload = _run(
        tripled_qpcm, "lc-css-split", dump=dump, low_weight_class_count=0, tmp_dir=str(tmp_path), max_exhaustive_rows=0
    )
    return np.atleast_2d(read_native_matrix(str(dump))), payload


def test_lc_generation_rows_are_the_inverse_mapped_split_feed(tmp_path: Path) -> None:
    symp = _split_symp(STEANE, STEANE)
    scrambled, true_ids = _scramble(symp, seed=41)
    rows, payload = _generate_lc_rows(_tripled(scrambled), tmp_path, "steane_lc")
    assert payload.get("lw_search_representation") == "lc-css-split"
    assert payload.get("lw_rows_lifted_to_tripled") is True
    disclosure = payload["lc_css_split"]
    assert disclosure["verified"] is True
    assert disclosure["rows_inverse_mapped_to_original_frame"] is True
    assert len(disclosure["axis_maps"]) == 7
    assert payload["css_split"]["purification"]["applied"] is True
    for side in ("x", "z"):
        evidence = payload["css_split"]["sides"][side]["engine_evidence"]
        # The applied duration is the search share of the requested cutoff: none without a timer.
        assert 0.0 <= evidence["native_params"]["lowWeightTimeoutSec"] <= evidence["params"]["lowWeightTimeoutSec"]
    # Every feed row lies in the ORIGINAL scrambled rowspace, and the feed is
    # exactly the image of the split-frame feed under the true scramble.
    _assert_rows_reduce_to_zero(_tripled(scrambled), rows)
    reference_dump = tmp_path / "steane_css.bmat"
    reference = _run(_tripled(symp), dump=reference_dump, low_weight_class_count=0, tmp_dir=str(tmp_path))
    assert bool(reference.get("completion_exact")) is True
    reference_rows = np.atleast_2d(read_native_matrix(str(reference_dump)))
    assert _row_set(rows) == _row_set(_tripled(apply_axis_maps(reference_rows[:, :14], true_ids)))


@pytest.mark.medium
@needs_native
@pytest.mark.parametrize("name,scramble_seed,order", [("qgpu24", 51, 384), ("bb72", 61, None)])
def test_lc_css_scrambled_order_gate(tmp_path: Path, name: str, scramble_seed: int, order: int | None) -> None:
    """Scrambled + row-mixed input: lc-css-split == symplectic control on the SAME input."""
    symp = _split_symp(*(_qgpu("24_8_3") if name == "qgpu24" else _bb(6, 6)))
    scrambled, _ = _scramble(symp, seed=scramble_seed)
    rows, payload = _generate_lc_rows(_tripled(scrambled), tmp_path, name)
    assert payload["lc_css_split"]["verified"] is True
    _assert_rows_reduce_to_zero(_tripled(scrambled), rows)
    order_lc, lc_payload = _native_order(scrambled, "lc-css-split", tmp_path / "lc")
    order_symplectic, _ = _native_order(scrambled, "symplectic", tmp_path / "symp")
    assert order_lc == order_symplectic
    if order is not None:
        assert order_lc == order
    assert lc_payload["lc_css_split"]["verified"] is True


# ---------------------------------------------------------------------------
# LC-CSS bounds: streaming equals the dense reference, memory is bounded
# ---------------------------------------------------------------------------


def _dense_rowspace(basis: np.ndarray) -> np.ndarray:
    """A dense enumeration, the order reference."""
    s = int(basis.shape[0])
    words = np.zeros((1 << s, int(basis.shape[1])), dtype=np.uint8)
    for i in range(s):
        half = 1 << i
        words[half : 2 * half] = words[:half] ^ (basis[s - 1 - i] & 1).astype(np.uint8)
    return words


def _dense_pool(basis: np.ndarray, class_count: int, cap: int) -> np.ndarray:
    """A dense harvest, the pool reference."""
    n = int(basis.shape[1]) // 2
    words = _dense_rowspace(basis)[1:]
    weights = (words[:, :n].astype(bool) | words[:, n:].astype(bool)).sum(axis=1)
    keep = words[np.isin(weights, np.unique(weights)[:class_count])]
    keep_weights = (keep[:, :n].astype(bool) | keep[:, n:].astype(bool)).sum(axis=1)
    order = np.lexsort((np.array([row.tobytes() for row in keep]), keep_weights))
    return keep[order[:cap]].astype(np.int8)


def _dense_relations(sym: np.ndarray) -> np.ndarray:
    """A pool x pool x qubits broadcast, the value reference."""
    m = int(sym.shape[0])
    if m == 0:
        return np.zeros((0, 0), dtype=np.int8)
    nz = sym > 0
    shared = nz[:, None, :] & nz[None, :, :]
    eq = (sym[:, None, :] == sym[None, :, :]) & shared
    shared_any = shared.any(axis=2)
    rel = np.zeros((m, m), dtype=np.int8)
    rel[shared_any] = 3
    rel[shared_any & ~eq.any(axis=2)] = 2
    rel[shared_any & ~(shared & ~eq).any(axis=2)] = 1
    np.fill_diagonal(rel, 0)
    return rel


def _peak_bytes(function: Callable[[], object]) -> int:
    tracemalloc.start()
    try:
        baseline = tracemalloc.get_traced_memory()[0]
        function()
        return tracemalloc.get_traced_memory()[1] - baseline
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("block_rows", [1, 8, 4096])
def test_streaming_enumeration_digest_matches_the_dense_order(block_rows: int) -> None:
    rng = np.random.default_rng(2026)
    for _ in range(12):
        basis = rng.integers(0, 2, size=(int(rng.integers(1, 11)), int(rng.integers(1, 9)) * 2)).astype(np.int8)
        streamed = hashlib.sha256(
            b"".join(block.tobytes() for _, block in _rowspace_blocks(basis, block_rows=block_rows))
        ).hexdigest()
        assert streamed == hashlib.sha256(_dense_rowspace(basis).tobytes()).hexdigest()


@pytest.mark.parametrize("cap", [1, 200])
def test_streaming_harvest_pool_matches_the_dense_pool(cap: int) -> None:
    rng = np.random.default_rng(4242)
    checked = 0
    while checked < 12:
        basis = gf2_rref_rows(rng.integers(0, 2, size=(int(rng.integers(1, 12)), int(rng.integers(1, 10)) * 2)))
        if basis.shape[0] == 0:
            continue
        checked += 1
        reference = _dense_pool(basis, 2, cap)
        for block_rows in (1, 64, 4096):
            pool, _ = _enumeration_harvest(
                basis, class_count=2, cap=cap, block_rows=block_rows, row_cap=0, deadline=None
            )
            assert np.array_equal(pool, reference), (basis.shape, cap, block_rows)


def test_enumeration_peak_is_published_bounded_and_far_below_the_dense_allocation() -> None:
    """The 2 GiB dense allocation at s=24, cols=128 becomes a bounded stream."""
    basis = gf2_rref_rows(np.random.default_rng(99).integers(0, 2, size=(24, 128)).astype(np.int8))
    plan = LcCssBudget()
    block_rows, fitted_cap, published, fits = _enumeration_plan(
        int(basis.shape[0]),
        128,
        requested=plan.enumeration_block_rows,
        cap=plan.pool_cap,
        ceiling_bytes=plan.memory_ceiling_bytes(),
    )
    assert fits and fitted_cap == plan.pool_cap
    measured = _peak_bytes(
        lambda: _enumeration_harvest(
            basis, class_count=2, cap=fitted_cap, block_rows=block_rows, row_cap=0, deadline=None
        )
    )
    dense_predecessor = (1 << int(basis.shape[0])) * 128
    assert measured <= published <= plan.memory_ceiling_bytes()
    assert dense_predecessor > 2_000_000_000
    assert measured * 100 < dense_predecessor


@pytest.mark.parametrize("chunk_rows", [1, 16])
def test_packed_relation_matches_the_dense_broadcast(chunk_rows: int) -> None:
    rng = np.random.default_rng(31337)
    for _ in range(15):
        sym = rng.integers(0, 4, size=(int(rng.integers(0, 40)), int(rng.integers(1, 70)))).astype(np.int8)
        assert np.array_equal(_pairwise_relations(sym, chunk_rows=chunk_rows), _dense_relations(sym))


@pytest.mark.parametrize(("m", "n"), [(72, 72), (288, 288)])
def test_relation_peak_memory_stays_within_its_published_bound(m: int, n: int) -> None:
    sym = np.random.default_rng(m * 1000 + n).integers(0, 4, size=(m, n)).astype(np.int8)
    plan = LcCssBudget()
    fitted, chunk, published = _relation_plan(m, n, ceiling_bytes=plan.memory_ceiling_bytes())
    assert fitted == m
    assert published == relation_stage_bytes(m, n, chunk) <= plan.memory_ceiling_bytes()
    measured = _peak_bytes(lambda: _pairwise_relations(sym, chunk_rows=chunk))
    assert measured <= published
    assert _peak_bytes(lambda: _dense_relations(sym)) > measured


def test_relation_plan_refuses_a_ceiling_that_cannot_hold_two_elements() -> None:
    fitted, _chunk, peak = _relation_plan(200, 288, ceiling_bytes=16)
    assert fitted == 0
    assert peak > 16


def test_rank_only_defect_matches_full_decomposition_exhaustively_and_randomly() -> None:
    """The cheaper score is an exact rank-nullity identity, not a heuristic."""
    rng = np.random.default_rng(914)
    for n, attempts in ((3, 6**3), (7, 160)):
        basis = gf2_rref_rows(rng.integers(0, 2, size=(min(2 * n, n + 3), 2 * n), dtype=np.int8))
        evaluator = _AxisDefectEvaluator(basis)
        budget = _ExactEvalBudget(attempts)
        if n == 3:
            assignments = (np.asarray(combo, dtype=np.uint8) for combo in itertools.product(range(6), repeat=3))
        else:
            assignments = (rng.integers(0, 6, size=n, dtype=np.uint8) for _ in range(attempts))
        for map_ids in assignments:
            score = evaluator.score(map_ids, budget=budget)
            _, _, s, a, b = css_rowspace_decompose(apply_axis_maps(basis, map_ids))
            assert score is not None and int(score) == int(a + b)
            assert int(s) == int(basis.shape[0])


# ---------------------------------------------------------------------------
# LC-CSS budgets: a miss is worded as a miss, found implies exact
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_exact_evals", 0),
        ("pool_cap", 0),
        ("harvest_trials", 0),
        ("harvest_timeout_sec", 0.0),
        ("max_relation_bytes", 0),
        ("top_clusters", 0),
        ("max_cluster_pairs", 0),
        ("consistent_subset_starts", 0),
        ("enumeration_row_cap", 1),
    ],
)
def test_each_zero_budget_yields_the_within_this_budget_wording(field: str, value: object) -> None:
    """Each zero budget returns a miss whose reason carries the within-this-budget wording."""
    detection = detect_lc_css_axis_maps(_scrambled_steane(), seed=SEED, budget=LcCssBudget(**{field: value}))
    assert detection.found is False, (field, detection.stats)
    reason = str(detection.stats["miss_reason"])
    assert reason.startswith(LC_CSS_MISS_PREFIX), reason
    assert "NOT a certificate that the code is outside the LC-CSS class" in reason
    assert detection.stats["budget"][field] == value


def test_zero_exact_evaluation_budget_performs_no_evaluation_at_all() -> None:
    """max_exact_evals=0 must not buy the identity-frame evaluation."""
    for matrix in (_split_symp(STEANE, STEANE), _scrambled_steane(), _scrambled_qgpu24()):
        detection = detect_lc_css_axis_maps(matrix, seed=SEED, budget=LcCssBudget(max_exact_evals=0))
        assert detection.found is False
        assert detection.stats["exact_evals"] == detection.stats["exact_evals_total"] == 0
        assert detection.stats["verification_evals"] == 0


def test_generator_stage_draws_from_the_shared_evaluation_ceiling() -> None:
    """The disclosed total is the true total: no stage has a private allowance."""
    scrambled = _scrambled_qgpu24()
    for ceiling in (1, 2, 5, 17, 240):
        detection = detect_lc_css_axis_maps(scrambled, seed=SEED, budget=LcCssBudget(max_exact_evals=ceiling))
        assert int(detection.stats["exact_evals"]) <= ceiling
        generator = detection.stats.get("generator_pool")
        if isinstance(generator, dict):
            assert int(generator["exact_evals"]) <= int(detection.stats["exact_evals"])


def test_memory_budget_fails_closed_with_the_miss_wording() -> None:
    tight = detect_lc_css_axis_maps(_scrambled_qgpu24(), seed=SEED, budget=LcCssBudget(memory_budget_mb=0.0005))
    assert tight.found is False
    reason = str(tight.stats["miss_reason"])
    assert reason.startswith(LC_CSS_MISS_PREFIX)
    assert "NOT a certificate that the code is outside the LC-CSS class" in reason
    assert tight.stats["truncation"]["any"] is True and tight.stats["truncation"]["pool_truncated"] is True
    memory = tight.stats["memory"]
    assert int(memory["relation_peak_bytes"]) <= int(memory["ceiling_bytes"])
    assert int(memory["enumeration_peak_bytes"]) <= int(memory["ceiling_bytes"])

    # A ceiling that cannot hold one retained row refuses the harvest outright.
    refused = detect_lc_css_axis_maps(_scrambled_qgpu24(), seed=SEED, budget=LcCssBudget(memory_budget_mb=0.00001))
    assert refused.found is False
    assert refused.stats["truncation"]["harvest_refused"] is True
    assert str(refused.stats["miss_reason"]).startswith(LC_CSS_MISS_PREFIX)


def test_truncation_is_visible_whenever_a_bound_actually_bit() -> None:
    untruncated = detect_lc_css_axis_maps(_scrambled_steane(), seed=SEED)
    assert untruncated.found
    assert untruncated.stats["truncation"]["any"] is False
    # The DEFAULT pool cap already discards witnesses on this fixture.
    default_qgpu = detect_lc_css_axis_maps(_scrambled_qgpu24(), seed=SEED)
    assert default_qgpu.found
    assert default_qgpu.stats["truncation"]["pool_truncated"] is True
    assert int(default_qgpu.stats["harvest_stats"]["harvest_candidates"]) > int(default_qgpu.stats["pool"])
    budget = LcCssBudget(pool_cap=8, top_clusters=2)
    assert detect_lc_css_axis_maps(_scrambled_qgpu24(), seed=SEED, budget=budget).stats["truncation"]["pool_truncated"]
    budget = LcCssBudget(enumeration_row_cap=64)
    capped = detect_lc_css_axis_maps(_scrambled_qgpu24(), seed=SEED, budget=budget)
    assert capped.stats["truncation"]["enumeration_truncated"] is True


def test_no_budget_can_produce_a_found_verdict_the_exact_gate_rejects() -> None:
    """Sweep budgets on positive and negative fixtures: found => exact; [[5,1,3]] never found."""
    fixtures = {
        "scrambled-steane": (_scrambled_steane(), 6),
        "scrambled-qgpu24": (_scrambled_qgpu24(), 16),
        "five-qubit": (_five_qubit_code(), None),
    }
    budgets = [
        LcCssBudget(),
        LcCssBudget(max_exact_evals=1),
        LcCssBudget(max_exact_evals=3),
        LcCssBudget(pool_cap=4),
        LcCssBudget(pool_cap=0),
        LcCssBudget(top_clusters=1),
        LcCssBudget(max_cluster_pairs=1),
        LcCssBudget(consistent_subset_starts=1),
        LcCssBudget(consistent_subset_starts=8),
        LcCssBudget(ascent_max_sweeps=0),
        LcCssBudget(memory_budget_mb=0.01),
        LcCssBudget(enumeration_rank_limit=0),
        LcCssBudget(generator_max_exact_evals=0),
        LcCssBudget(pool_cap=1000, consistent_subset_starts=16, top_clusters=8, max_cluster_pairs=64),
    ]
    for name, (matrix, rank) in fixtures.items():
        for budget in budgets:
            detection = detect_lc_css_axis_maps(matrix, seed=SEED, budget=budget)
            if detection.found:
                assert rank is not None, "the exhaustively proven non-LC-CSS code is never found"
                _assert_exactly_css(matrix, detection.map_ids, rank)
            else:
                assert str(detection.stats["miss_reason"]).startswith(LC_CSS_MISS_PREFIX), (name, budget)
            assert int(detection.stats["exact_evals"]) <= int(budget.max_exact_evals)
    assert (
        detect_lc_css_axis_maps(_five_qubit_code(), seed=SEED, budget=LcCssBudget(max_exact_evals=10_000)).found
        is False
    )


# ---------------------------------------------------------------------------
# LC-CSS determinism
# ---------------------------------------------------------------------------


def test_seeded_subset_starts_are_reproducible_conflict_free_and_plural() -> None:
    rng = np.random.default_rng(5)
    for _ in range(12):
        m = int(rng.integers(6, 45))
        rel = rng.integers(0, 4, size=(m, m)).astype(np.int8)
        rel = np.minimum(rel, rel.T)
        np.fill_diagonal(rel, 0)
        for seed in (0, 7, 1234):
            runs = [
                [start.tobytes() for start in _consistent_subset_starts(rel, starts=4, seed=seed)] for _ in range(3)
            ]
            assert runs[0] == runs[1] == runs[2]
            for start in _consistent_subset_starts(rel, starts=4, seed=seed):
                assert not (rel[np.ix_(start, start)] == 3).any()
    # Several starts replace the single irreversible greedy deletion.
    rng = np.random.default_rng(17)
    multiples = 0
    for _ in range(20):
        m = int(rng.integers(8, 40))
        rel = rng.integers(0, 4, size=(m, m)).astype(np.int8)
        rel = np.minimum(rel, rel.T)
        np.fill_diagonal(rel, 0)
        starts = _consistent_subset_starts(rel, starts=4, seed=3)
        assert 1 <= len(starts) <= 4
        multiples += len(starts) > 1
    assert multiples >= 15


def test_detection_is_reproducible_across_repeats_and_thread_counts() -> None:
    for matrix in (_scrambled_steane(), _scrambled_qgpu24()):
        results = set()
        for threads in (1, 1, 2, 4, 8):
            detection = detect_lc_css_axis_maps(matrix, seed=SEED, threads=threads)
            assert detection.stats["truncation"]["harvest_timeout_hit"] is False
            results.add(
                (
                    detection.found,
                    np.asarray(detection.map_ids, dtype=np.uint8).tobytes(),
                    str(detection.stats["harvest"]),
                    int(detection.stats["exact_evals"]),
                )
            )
        assert len(results) == 1


def test_fixed_seed_axis_maps_are_pinned() -> None:
    """A fixed seed and budget give the pinned axis assignment on each code."""
    expected = {
        "steane": [5, 0, 0, 5, 5, 4, 4],
        "qgpu24": [1, 1, 1, 3, 4, 4, 4, 5, 0, 4, 0, 5, 4, 4, 4, 4, 2, 4, 2, 2, 0, 5, 5, 3],
        "five": [1, 2, 2, 1, 0],
    }
    for name, matrix in {
        "steane": _scrambled_steane(),
        "qgpu24": _scrambled_qgpu24(),
        "five": _five_qubit_code(),
    }.items():
        detection = detect_lc_css_axis_maps(matrix, seed=SEED)
        assert np.asarray(detection.map_ids, dtype=np.uint8).tolist() == expected[name]


@pytest.mark.parametrize("seed", [3, 11])
def test_lc_css_returned_axis_map_has_zero_defect(seed: int) -> None:
    """A found per-qubit axis map sends the rowspace onto a CSS one: dim S_X + dim S_Z == dim S."""
    rng = np.random.default_rng(seed)
    hx = np.asarray([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.int8)
    symplectic = _split_symp(hx, hx)
    scrambled = apply_axis_maps(symplectic, rng.integers(0, 6, size=hx.shape[1]).astype(np.uint8))
    detection = detect_lc_css_axis_maps(scrambled, seed=seed)
    assert detection.found and detection.map_ids is not None
    _hx, _hz, rank, x_dim, z_dim = css_rowspace_decompose(apply_axis_maps(scrambled, detection.map_ids))
    assert rank == int(gf2_rref_rows(scrambled).shape[0])
    assert x_dim + z_dim == rank


def test_exact_lc_css_search_agrees_with_brute_force_over_every_axis_map():
    """The pruned depth-first search decides LC-CSS exactly: compared with all 6^n assignments."""
    import itertools

    from autkit._linalg.gf2_rref import binary_rows_rank
    from autkit.low_weight.lc_css import exact_lc_css_axis_maps
    from autkit.low_weight.symplectic_representation import apply_axis_maps

    def css_after(rows, ids):
        mapped = apply_axis_maps(rows, np.asarray(ids, dtype=np.uint8))
        n = rows.shape[1] // 2
        return binary_rows_rank(mapped[:, :n]) + binary_rows_rank(mapped[:, n:]) == binary_rows_rank(rows)

    rng = np.random.default_rng(11)
    outcomes = set()
    for _ in range(60):
        n = int(rng.integers(3, 6))
        rows = rng.integers(0, 2, (int(rng.integers(1, n)), 2 * n)).astype(np.int8)
        omega = np.block(
            [
                [np.zeros((n, n), np.int8), np.eye(n, dtype=np.int8)],
                [np.eye(n, dtype=np.int8), np.zeros((n, n), np.int8)],
            ]
        )
        if np.any((rows @ omega @ rows.T) % 2):
            continue
        result = exact_lc_css_axis_maps(rows)
        brute = any(css_after(rows, ids) for ids in itertools.product(range(6), repeat=n))
        assert result.finished and (result.map_ids is not None) == brute
        if result.map_ids is not None:
            assert css_after(rows, result.map_ids)
        outcomes.add(brute)
    assert outcomes == {True, False}
