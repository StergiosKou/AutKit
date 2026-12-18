"""Detector error model matrices and DEM isomorphism/automorphisms."""

from __future__ import annotations

from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest
from _code_fixtures import REPO_CODES, import_stim

import autkit
import autkit.quantum.dem_matrices as dem_matrices_module
from autkit._linalg.gf2_factor import GF2RowSpace
from autkit._linalg.gf2_rref import gf2_rref_basis
from autkit.automorphism.code_isomorphism_search import validate_binary_code_isomorphism
from autkit.quantum.css_code import gf2_kernel_basis
from autkit.quantum.dem_isomorphism import (
    apply_dem_column_permutation,
    find_dem_isomorphism,
    validate_dem_isomorphism,
)
from autkit.quantum.dem_matrices import (
    DemIsomorphismBudget,
    DemIsomorphismLimitError,
    DemPreprocessBudget,
    DemPreprocessLimitError,
    DetectorCoordinateFilter,
    chromobius_coordinate_filter,
    prepare_dem_code_matrix,
)


def _run(dem, **kwargs: object):
    """Prepare ``dem`` (a stim DEM, DEM text or duck DEM); mechanisms over detectors unless overridden."""
    if isinstance(dem, str):
        dem = import_stim().DetectorErrorModel(dem)
    kwargs.setdefault("row_scope", "detectors")
    kwargs.setdefault("duplicate_semantics", "mechanisms")
    return prepare_dem_code_matrix(dem, **kwargs)


def _prepare(text: str, **kwargs: object):
    return _run(text, duplicate_semantics="effect-parity", **kwargs)


def _refused(dem, reason: str, **kwargs: object) -> None:
    with pytest.raises(DemPreprocessLimitError) as raised:
        _run(dem, **kwargs)
    assert raised.value.reason == reason


def _boom(*_args: object, **_kwargs: object):
    raise AssertionError("must not be reached")


def _duck(*, detectors=0, observables=0, errors=0, coordinates=None, instructions=tuple, module=None, **extra):
    """A duck-typed DEM; ``module='stim.fake'`` spoofs a stim class name and module."""
    namespace = {
        "num_detectors": detectors,
        "num_observables": observables,
        "num_errors": errors,
        "get_detector_coordinates": lambda _self, *a, **k: (coordinates or (lambda *a, **k: {}))(*a, **k),
        "__iter__": lambda _self: iter(instructions()),
        **extra,
    }
    if module:
        namespace["__module__"] = module
    return type("DetectorErrorModel" if module else "DuckDem", (), namespace)()


def _target(value: int = 0):
    return SimpleNamespace(
        val=value,
        is_separator=lambda: False,
        is_relative_detector_id=lambda: True,
        is_logical_observable_id=lambda: False,
    )


def _error(probability, targets=tuple):
    return SimpleNamespace(type="error", args_copy=lambda: iter((probability,)), targets_copy=lambda: iter(targets()))


def test_joint_scope_deduplicates_undecomposed_effects_and_keeps_rows() -> None:
    prepared = _prepare(
        "error(0.1) D0 D1 L0\nerror(0.2) D0 D1 L0\nerror(0.2) D1 D2\nerror(0.3) L0\ndetector D3",
        row_scope="detectors-and-observables",
        drop_zero_probability=False,
        drop_zero_effects=False,
        reduce_rows=False,
    )
    expected = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0], [1, 0, 1]], dtype=np.uint8)
    np.testing.assert_array_equal(prepared.matrix, expected)


def test_separator_bearing_dem_fails_closed() -> None:
    stim = import_stim()
    dem = stim.DetectorErrorModel("error(0.1) D0 ^ D1")

    with pytest.raises(ValueError, match="decompose_errors=False"):
        prepare_dem_code_matrix(
            dem,
            row_scope="detectors",
            duplicate_semantics="mechanisms",
        )


def test_empty_and_shift_only_dems_have_stable_empty_outputs() -> None:
    joint = _prepare(
        "detector D0\ndetector D1",
        row_scope="detectors-and-observables",
        drop_zero_probability=False,
        drop_zero_effects=False,
        reduce_rows=False,
    )
    assert joint.matrix.shape == (2, 0)
    prepared = _prepare("shift_detectors 5")
    assert prepared.matrix.shape == (0, 0)
    assert len(prepared.report.structural_sha256) == 64


def test_timeout_includes_dem_metadata(clock) -> None:
    def slow_detectors(_self) -> int:
        clock.advance(0.04)
        return 0

    _refused(_duck(num_detectors=property(slow_detectors)), "timeout", timeout_sec=0.01)


def test_effect_parity_merges_priors_tracks_sources_and_removes_zero_effects() -> None:
    prepared = _prepare(
        "error(0) D0\nerror(0.1) D0 D1\nerror(0.2) D0 D1\nerror(1) D2\nerror(1) D2\n"
        "error(0.3) L0\nerror(0.4)\ndetector D3",
        reduce_rows=False,
    )

    np.testing.assert_array_equal(prepared.matrix, np.array([[1], [1], [0], [0]], dtype=np.uint8))
    np.testing.assert_allclose(prepared.probabilities, [0.26], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(prepared.source_group(0), [1, 2])
    report = prepared.report
    assert (report.zero_probability_dropped, report.observable_only_zero_dropped, report.targetless_zero_dropped) == (
        1,
        1,
        1,
    )
    assert (report.merged_zero_probability_dropped, report.duplicate_columns_merged, report.output_columns) == (1, 2, 1)
    retained_mechanisms = (
        report.source_errors
        - report.zero_probability_dropped
        - report.observable_only_zero_dropped
        - report.targetless_zero_dropped
        - report.normalization_zero_dropped
        - report.projection_zero_dropped
        - report.boundary_dropped
    )
    assert retained_mechanisms == 4
    assert (
        retained_mechanisms - report.duplicate_columns_merged - report.merged_zero_probability_dropped
        == report.output_columns
    )


@pytest.mark.parametrize("reduce_rows", [False, True])
def test_prepared_dem_arrays_are_read_only(reduce_rows: bool) -> None:
    prepared = _prepare("error(0.1) D0 D1\nerror(0.2) D1 D2\ndetector(1, 2) D0", reduce_rows=reduce_rows)
    arrays = (
        prepared.matrix,
        prepared.probabilities,
        prepared.source_offsets,
        prepared.source_indices,
        prepared.selected_detector_indices,
        prepared.source_group(0),
    )
    snapshots = [value.copy() for value in arrays]
    for value in arrays:
        assert not value.flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE"):
            value.setflags(write=True)
    for value, snapshot in zip(arrays, snapshots, strict=True):
        np.testing.assert_array_equal(value, snapshot)


def test_prepared_dem_working_budget_prices_immutable_publication_copy() -> None:
    text = "error(0.1) D0 D1\nerror(0.2) D1 D2\ndetector(1, 2) D0"
    common = {"reduce_rows": False}
    baseline = _run(text, **common)
    required = baseline.report.working_bytes_estimate
    assert required >= baseline.report.output_bytes + baseline.matrix.nbytes
    exact = _run(text, budget=DemPreprocessBudget(max_working_bytes=required), **common)
    assert exact.report.working_bytes_estimate == required
    _refused(text, "max_working_bytes", budget=DemPreprocessBudget(max_working_bytes=required - 1), **common)


@pytest.mark.parametrize(
    "probability_tokens",
    [
        ("0", "5e-324", "1e-300"),
        ("0.49999999999999994", "0.5000000000000001"),
        ("0.9999999999999999", "1", "5e-324"),
        ("1e-16", "0.1", "0.2", "0.5", "0.9", "0.9999999999999999"),
    ],
)
def test_effect_parity_prior_matches_independent_high_precision_odd_parity_oracle(
    probability_tokens: tuple[str, ...],
) -> None:
    from decimal import Decimal, localcontext

    stim = import_stim()
    dem = stim.DetectorErrorModel("\n".join(f"error({token}) D0" for token in probability_tokens))
    input_probabilities = [float(instruction.args_copy()[0]) for instruction in dem if instruction.type == "error"]
    with localcontext() as context:
        context.prec = 400
        even_minus_odd = Decimal(1)
        for probability in input_probabilities:
            even_minus_odd *= Decimal(1) - Decimal(2) * Decimal.from_float(probability)
        expected = float((Decimal(1) - even_minus_odd) / Decimal(2))

    prepared = prepare_dem_code_matrix(
        dem,
        row_scope="detectors",
        duplicate_semantics="effect-parity",
        reduce_rows=False,
    )

    assert prepared.matrix.shape == (1, 1)
    np.testing.assert_array_max_ulp(prepared.probabilities, np.asarray([expected]), maxulp=8)
    expected_sources = np.flatnonzero(np.asarray(input_probabilities) != 0.0)
    np.testing.assert_array_equal(prepared.source_group(0), expected_sources)


def test_exact_even_parity_prior_is_removed_with_all_its_provenance() -> None:
    prepared = _prepare("error(1) D0\nerror(1) D0", reduce_rows=False)

    assert prepared.matrix.shape == (1, 0)
    assert prepared.probabilities.size == prepared.source_indices.size == 0
    np.testing.assert_array_equal(prepared.source_offsets, [0])
    assert prepared.report.duplicate_columns_merged == prepared.report.merged_zero_probability_dropped == 1


def test_compact_provenance_reconstructs_surviving_source_ordinals_exactly_once() -> None:
    prepared = _prepare(
        "error(0) D0\nerror(0.1) D0\nerror(0.2) D0\nerror(0.3) D1\nerror(0.4) D1\nerror(0.5) D2 D2\n"
        "error(0.6) L0\nerror(0.7)\nerror(1) D3\nerror(1) D3\nerror(0.8) D4",
        reduce_rows=False,
    )

    groups = [prepared.source_group(column).tolist() for column in range(prepared.matrix.shape[1])]
    assert groups == [[1, 2], [3, 4], [10]]
    reconstructed = [source for group in groups for source in group]
    assert reconstructed == [1, 2, 3, 4, 10]
    assert len(reconstructed) == len(set(reconstructed))
    assert set(reconstructed).isdisjoint({0, 5, 6, 7, 8, 9})
    expected = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=np.uint8)
    np.testing.assert_array_equal(prepared.matrix, expected)
    report = prepared.report
    assert report.zero_probability_dropped == report.normalization_zero_dropped == 1
    assert report.observable_only_zero_dropped == report.targetless_zero_dropped == 1
    assert report.merged_zero_probability_dropped == 1


def test_repeated_target_cancellation_is_not_reported_as_targetless() -> None:
    prepared = _prepare("error(0.1) D0 D0\nerror(0.2) L0 L0\nerror(0.3)\ndetector D0", reduce_rows=False)

    assert prepared.matrix.shape == (1, 0)
    report = prepared.report
    assert (report.normalization_zero_dropped, report.targetless_zero_dropped) == (2, 1)
    assert (report.observable_only_zero_dropped, report.expanded_raw_targets) == (0, 4)


def test_mechanism_semantics_preserves_duplicate_physical_coordinates() -> None:
    prepared = _run("error(0.1) D0 D1\nerror(0.2) D0 D1\nerror(1) D2\nerror(1) D2", reduce_rows=False)

    assert prepared.matrix.shape == (3, 4)
    np.testing.assert_array_equal(prepared.matrix[:, 0], prepared.matrix[:, 1])
    np.testing.assert_array_equal(prepared.matrix[:, 2], prepared.matrix[:, 3])
    np.testing.assert_allclose(prepared.probabilities, [0.1, 0.2, 1.0, 1.0])
    np.testing.assert_array_equal(prepared.source_offsets, np.arange(5))
    np.testing.assert_array_equal(prepared.source_indices, np.arange(4))
    assert prepared.report.duplicate_columns_merged == 0
    assert prepared.report.rank is None


def test_final_row_scope_precedes_duplicate_merging() -> None:
    text = "error(0.1) D0\nerror(0.2) D0 L0\ndetector D1"
    detector_only = _prepare(text, reduce_rows=False)
    joint = _prepare(text, row_scope="detectors-and-observables", reduce_rows=False)

    assert detector_only.matrix.shape == (2, 1)
    np.testing.assert_allclose(detector_only.probabilities, [0.26])
    assert joint.matrix.shape == (3, 2)
    assert detector_only.report.row_scope == "detectors"
    assert joint.report.row_scope == "detectors-and-observables"


def test_coordinate_projection_and_closed_boundary_policies_are_explicit() -> None:
    text = (
        "error(0.1) D0\nerror(0.2) D1\nerror(0.3) D0 D1\nerror(0.4) D2\n"
        "detector(0, 0, 0, 0) D0\ndetector(0, 0, 0, 3) D1\ndetector(0, 0, 0, 4) D2"
    )
    projected = _prepare(text, chromobius_basis="Z", boundary_policy="project", reduce_rows=False)
    np.testing.assert_array_equal(projected.selected_detector_indices, [1, 2])
    np.testing.assert_array_equal(projected.matrix, np.eye(2, dtype=np.uint8))
    np.testing.assert_allclose(projected.probabilities, [0.38, 0.4])
    report = projected.report
    assert (report.crossing_mechanisms, report.projection_zero_dropped, report.duplicate_columns_merged) == (1, 1, 1)

    default_closed = _prepare(text, chromobius_basis="Z", reduce_rows=False)
    np.testing.assert_array_equal(default_closed.matrix, np.eye(2, dtype=np.uint8))
    np.testing.assert_allclose(default_closed.probabilities, [0.2, 0.4])
    assert (default_closed.report.crossing_mechanisms, default_closed.report.boundary_dropped) == (1, 2)
    assert default_closed.report.boundary_policy == "closed"
    equivalent = _prepare(text, chromobius_basis="Z", boundary_policy="closed", reduce_rows=False)
    np.testing.assert_array_equal(equivalent.matrix, default_closed.matrix)
    np.testing.assert_array_equal(equivalent.probabilities, default_closed.probabilities)
    assert equivalent.report.boundary_policy == "closed"
    assert equivalent.report.structural_sha256 == default_closed.report.structural_sha256

    unfiltered_default = _prepare(text, reduce_rows=False)
    unfiltered_project = _prepare(text, boundary_policy="project", reduce_rows=False)
    assert unfiltered_default.report.boundary_policy == "project"
    assert unfiltered_default.report.structural_sha256 == unfiltered_project.report.structural_sha256
    np.testing.assert_array_equal(unfiltered_default.matrix, unfiltered_project.matrix)

    with pytest.raises(ValueError, match="crosses the selected detector boundary"):
        _prepare(text, chromobius_basis="Z", boundary_policy="error")
    outside_only = _prepare(
        "error(0.1) D0\nerror(0.2) D1\ndetector(0, 0, 0, 0) D0\ndetector(0, 0, 0, 3) D1",
        chromobius_basis="Z",
        boundary_policy="error",
        reduce_rows=False,
    )
    np.testing.assert_array_equal(outside_only.matrix, [[1]])
    assert (outside_only.report.crossing_mechanisms, outside_only.report.projection_zero_dropped) == (0, 1)


def test_boundary_policy_precedes_zero_probability_removal() -> None:
    text = "error(0) D0 D1\ndetector(0, 0, 0, 0) D0\ndetector(0, 0, 0, 3) D1"
    with pytest.raises(ValueError, match="crosses the selected detector boundary"):
        _prepare(text, chromobius_basis="Z", boundary_policy="error")
    for policy, zero_dropped, boundary_dropped in (("project", 1, 0), ("closed", 0, 1)):
        report = _prepare(text, chromobius_basis="Z", boundary_policy=policy, reduce_rows=False).report
        assert report.crossing_mechanisms == 1
        assert (report.zero_probability_dropped, report.boundary_dropped) == (zero_dropped, boundary_dropped)


def test_coordinate_filter_validates_missing_axes_and_canonicalizes_indices() -> None:
    text = "error(0.1) D0\nerror(0.2) D1\ndetector(7) D0\ndetector D1"
    with pytest.raises(ValueError, match="axis 1 is unavailable"):
        _run(text, coordinate_filter=DetectorCoordinateFilter(axis=1, minimum=0))
    excluded = _run(text, coordinate_filter=DetectorCoordinateFilter(axis=1, minimum=0, missing_coordinate="exclude"))
    assert excluded.matrix.shape == (0, 0)
    selected = _run(text, detector_indices=[1, 0], reduce_rows=False)
    np.testing.assert_array_equal(selected.selected_detector_indices, [0, 1])
    with pytest.raises(ValueError, match="duplicates"):
        _run(text, detector_indices=[0, 0])


def test_chromobius_auto_matches_unique_logical_basis() -> None:
    selected = _prepare(
        "error(0.1) D0\nerror(0.2) D1 L0\ndetector(0, 0, 0, 0) D0\ndetector(0, 0, 0, 3) D1",
        chromobius_basis="auto",
        boundary_policy="closed",
        reduce_rows=False,
    )
    assert selected.report.selected_chromobius_basis == "Z"
    np.testing.assert_array_equal(selected.selected_detector_indices, [1])
    np.testing.assert_array_equal(selected.matrix, [[1]])


def test_chromobius_auto_infers_basis_before_zero_prior_removal() -> None:
    selected = _prepare(
        "error(0) D0 L0\nerror(0.2) D0\nerror(0.3) D1\ndetector(0, 0, 0, 0) D0\ndetector(0, 0, 0, 3) D1",
        chromobius_basis="auto",
        drop_zero_probability=True,
        reduce_rows=False,
    )

    assert selected.report.selected_chromobius_basis == "X"
    np.testing.assert_array_equal(selected.selected_detector_indices, [0])
    np.testing.assert_array_equal(selected.matrix, [[1]])


_TWO_BASES = "detector(0, 0, 0, 0) D0\ndetector(0, 0, 0, 3) D1"


_THREE_BASES = "detector(0, 0, 0, 0.5) D0\ndetector(0, 0, 0, 4.5) D1\ndetector(0, 0, 0) D2"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (f"error(0.1) D0 L0\nerror(0.2) D1 L0\n{_TWO_BASES}", "both Chromobius detector bases"),
        (f"error(0.1) D0 D0 L0\n{_TWO_BASES}", "both Chromobius detector bases"),
        (f"error(0.1) D0 L0 L0\n{_TWO_BASES}", "neither Chromobius detector basis"),
        (f"error(0.1) D0 L0\nerror(0.2) D1 L0\n{_THREE_BASES}", "both Chromobius detector bases"),
        (f"error(0.1) D0 D1 L0\n{_THREE_BASES}", "neither Chromobius detector basis"),
        (f"error(0.1) D2 L0\n{_THREE_BASES}", "neither Chromobius detector basis"),
    ],
    ids=["ambiguous", "even-detector", "even-logical", "both", "mixed", "unclassified"],
)
def test_chromobius_auto_rejects_ambiguous_mixed_and_unclassified_logical_flips(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _run(text, chromobius_basis="auto")


def test_chromobius_fractional_masks_select_the_reference_detectors() -> None:
    text = (
        "error(0.1) D0\nerror(0.2) D1\nerror(0.3) D2\nerror(0.4) D3\nerror(0.5) D4 L0\nerror(0.6) D5\n"
        "error(0.7) D0 D3\nerror(0.8) D6\nerror(0.9) D7\n"
        "detector(0, 0, 0, 0) D0\ndetector(0, 0, 0, 0.6666666666666666) D1\ndetector(0, 0, 0, 2) D2\n"
        "detector(0, 0, 0, 3) D3\ndetector(0, 0, 0, 4.666666666666667) D4\ndetector(0, 0, 0, 5) D5\n"
        "detector(0, 0, 0) D6\ndetector(0, 0, 0, 2.5) D7"
    )
    result = _run(
        text,
        row_scope="detectors-and-observables",
        chromobius_basis="auto",
        boundary_policy="closed",
        reduce_rows=False,
    )
    expected_matrix = np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0]], dtype=np.uint8)
    assert result.report.selected_chromobius_basis == "Z"
    np.testing.assert_array_equal(result.selected_detector_indices, [3, 4, 5])
    np.testing.assert_array_equal(result.matrix, expected_matrix)
    np.testing.assert_array_equal(result.probabilities, [0.4, 0.5, 0.6])
    np.testing.assert_array_equal(result.source_indices, [3, 4, 5])


def test_row_reduction_uses_the_shared_canonical_gf2_rowspace() -> None:
    text = "error(0.1) D0 D1\nerror(0.2) D1 D2\nerror(0.3) D0 D2"
    raw = _run(text, reduce_rows=False)
    reduced = _run(text, reduce_rows=True)

    assert raw.matrix.shape == (3, 3)
    assert reduced.matrix.shape == (2, 3)
    assert (reduced.report.rank, reduced.report.redundant_rows_removed) == (2, 1)
    assert GF2RowSpace(raw.matrix).canonical_key == GF2RowSpace(reduced.matrix).canonical_key


def test_repeat_blocks_and_detector_shifts_stream_without_flattening() -> None:
    dem = import_stim().DetectorErrorModel("repeat 2 {\nerror(0.1) D0\nshift_detectors 1\n}")
    nested = _run(dem, reduce_rows=False)
    flat = _run(dem.flattened(), reduce_rows=False)

    np.testing.assert_array_equal(nested.matrix, np.eye(2, dtype=np.uint8))
    np.testing.assert_array_equal(nested.matrix, flat.matrix)
    np.testing.assert_allclose(nested.probabilities, flat.probabilities)
    assert nested.report.structural_sha256 == flat.report.structural_sha256


def test_stim_probability_values_are_preserved_exactly() -> None:
    # 0.12345671 and 0.12345672 print identically in stim: a text-keyed cache must not merge them.
    dem = import_stim().DetectorErrorModel(
        "error[precise](0.12345678901234567) D0\nerror(0.9876543210987654) D1 L0\nerror(0.12345671) D2\nerror(0.12345672) D2"
    )
    expected = np.asarray([instruction.args_copy()[0] for instruction in dem], dtype=np.float64)
    prepared = _run(dem, row_scope="detectors-and-observables", reduce_rows=False)
    np.testing.assert_array_equal(prepared.probabilities, expected)


@pytest.mark.parametrize("probability", [float("nan"), float("inf"), float("-inf")])
def test_builtin_float_probability_fast_path_rejects_nonfinite_values(probability: float) -> None:
    error = SimpleNamespace(type="error", args_copy=lambda: (probability,), targets_copy=lambda: ())
    dem = _duck(errors=1, instructions=lambda: [error])
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        _run(dem)


def test_zero_repeat_body_is_not_scanned_or_budgeted_as_live_targets() -> None:
    dense_dead_error = "error(0.1) " + " ".join(["D0"] * 129)
    prepared = _run(
        f"repeat 0 {{\n{dense_dead_error}\n}}",
        reduce_rows=False,
        budget=DemPreprocessBudget(max_target_visits=128),
    )
    assert prepared.matrix.shape == (0, 0)
    assert prepared.report.source_errors == prepared.report.expanded_raw_targets == 0

    # A streamed zero-count repeat body is never even copied.
    dead_repeat = SimpleNamespace(type="repeat", repeat_count=0, body_copy=_boom)
    dead = _run(_duck(instructions=lambda: [dead_repeat]), reduce_rows=False)
    assert dead.matrix.shape == (0, 0)


def test_tagged_stim_errors_are_metadata_only_and_keep_provenance() -> None:
    prepared = _run(
        "error[first tag](0.1) D0 L0\nerror[second](0.2) D1",
        row_scope="detectors-and-observables",
        reduce_rows=False,
    )

    np.testing.assert_array_equal(prepared.matrix, np.array([[1, 0], [0, 1], [1, 0]], dtype=np.uint8))
    np.testing.assert_array_equal(prepared.source_indices, [0, 1])
    assert prepared.report.expanded_raw_targets == 3
    # A count scan and a normalization scan.
    assert prepared.report.target_visits == 6
    with pytest.raises(ValueError, match="decompose_errors=False"):
        _run("error[tagged](0.1) D0 ^ D1")


def test_nonempty_duck_targets_are_consumed_incrementally_under_the_raw_cap() -> None:
    def endless():
        while True:
            yield _target()

    finite = _run(
        _duck(detectors=1, errors=1, instructions=lambda: [_error(0.1, lambda: [_target(), _target()])]),
        reduce_rows=False,
    )
    assert finite.matrix.shape == (1, 0)
    assert (finite.report.normalization_zero_dropped, finite.report.target_visits) == (1, 2)
    _refused(
        _duck(detectors=1, errors=1, instructions=lambda: [_error(0.1, endless)]),
        "max_target_visits",
        budget=DemPreprocessBudget(max_target_visits=128),
    )


def test_declared_size_budgets_fail_before_iteration_or_allocation() -> None:
    class NeverIterated:
        num_detectors = 0
        num_observables = 0
        num_errors = 2

        def get_detector_coordinates(self):
            raise AssertionError("preflight must happen before coordinates")

        def __iter__(self):
            raise AssertionError("preflight must happen before iteration")

    with pytest.raises(DemPreprocessLimitError, match="max_errors=1") as raised:
        prepare_dem_code_matrix(
            NeverIterated(),
            row_scope="detectors",
            duplicate_semantics="mechanisms",
            budget=DemPreprocessBudget(max_errors=1),
        )
    assert raised.value.reason == "max_errors"

    class TooManyRows(NeverIterated):
        num_detectors = 3
        num_errors = 0

    with pytest.raises(DemPreprocessLimitError, match="max_rows=2") as raised_rows:
        prepare_dem_code_matrix(
            TooManyRows(),
            row_scope="detectors",
            duplicate_semantics="mechanisms",
            budget=DemPreprocessBudget(max_rows=2),
        )
    assert raised_rows.value.reason == "max_rows"


def _endless_coordinates(*_args: object, **_kwargs: object):
    def values():
        while True:
            yield 0.0

    return {0: values()}


_WIDE = "error(0.1) " + " ".join(["D0"] * 4096)


_BUDGET_CASES = {
    "unbounded-coordinate-vector": (
        lambda: _duck(detectors=1, coordinates=_endless_coordinates),
        {"budget": DemPreprocessBudget(max_working_bytes=256)},
        "max_working_bytes",
    ),
    "stim-coordinate-query-chunk": (
        lambda: _duck(detectors=2, coordinates=_boom, instructions=_boom, module="stim.fake"),
        {"budget": DemPreprocessBudget(max_working_bytes=256)},
        "max_working_bytes",
    ),
    "raw-targets": (
        lambda: _WIDE,
        {"budget": DemPreprocessBudget(max_target_visits=128)},
        "max_target_visits",
    ),
    "wide-targets-working-memory": (
        lambda: _WIDE,
        {"budget": DemPreprocessBudget(max_target_visits=8192, max_working_bytes=16 << 10)},
        "max_working_bytes",
    ),
    "empty-repeat": (
        lambda: "repeat 100 {\nshift_detectors 0\n}",
        {"budget": DemPreprocessBudget(max_expanded_instructions=10)},
        "max_expanded_instructions",
    ),
    "coordinate-deadline": (
        lambda: _duck(detectors=1, coordinates=_endless_coordinates),
        {"budget": DemPreprocessBudget(max_working_bytes=1 << 30), "timeout_sec": 1e-6},
        "timeout",
    ),
}


@pytest.mark.parametrize("case", list(_BUDGET_CASES))
def test_budgets_refuse_before_allocation(case: str) -> None:
    make_dem, kwargs, reason = _BUDGET_CASES[case]
    _refused(make_dem(), reason, **kwargs)


def test_detector_index_selection_is_admitted_before_consuming_entries() -> None:
    class IndexBomb:
        next_calls = 0

        def __iter__(self):
            self.next_calls += 1
            yield 0

    indices = IndexBomb()
    _refused(
        _duck(detectors=1),
        "max_working_bytes",
        detector_indices=indices,
        budget=DemPreprocessBudget(max_working_bytes=200),
    )
    assert indices.next_calls == 0


def test_signature_working_budget_is_checked_before_a_1024_item_batch() -> None:
    width, mechanism_count = 1000, 200
    yielded = []

    def instructions():
        for _ in range(mechanism_count):
            yielded.append(1)
            yield _error(0.1, lambda: (_target(index) for index in range(width)))

    _refused(
        _duck(detectors=width, errors=mechanism_count, instructions=instructions),
        "max_working_bytes",
        reduce_rows=False,
        budget=DemPreprocessBudget(max_working_bytes=2 << 20),
    )
    assert len(yielded) < mechanism_count


def test_duplicate_coordinate_entries_are_rejected() -> None:
    def duplicate_items(*_args: object, **_kwargs: object):
        def items():
            while True:
                yield 0, ()

        return SimpleNamespace(items=items)

    with pytest.raises(ValueError, match="duplicate entry D0"):
        _run(_duck(detectors=1, coordinates=duplicate_items))


@pytest.mark.parametrize("timeout_sec", [None, 1.0], ids=["unbounded", "deadline"])
def test_stim_coordinates_are_equivalent_across_bounded_query_chunks(
    monkeypatch: pytest.MonkeyPatch, timeout_sec
) -> None:
    import_stim()
    monkeypatch.setattr(dem_matrices_module, "_STIM_COORDINATE_QUERY_CHUNK", 2)
    text = "detector(0, 1, 2, 0.5) D0\ndetector D1\ndetector(2, 3, 4, 4.5) D2\ndetector(3) D3\ndetector(4, 5) D4"
    prepared = _run(text, reduce_rows=False, timeout_sec=timeout_sec)
    assert prepared.selected_detector_coordinates == (
        (0.0, 1.0, 2.0, 0.5),
        (),
        (2.0, 3.0, 4.0, 4.5),
        (3.0,),
        (4.0, 5.0),
    )


class _ControlledDeadline:
    """Raise a timeout on the ``limit``-th check once ``active`` is set."""

    deadline = 10.0

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.active = False
        self.checks = 0

    def check(self) -> None:
        if self.active:
            self.checks += 1
            if self.checks >= self.limit:
                raise DemPreprocessLimitError("timeout", "forced timeout")


def test_timeout_inside_dem_materialization_returns_no_partial_matrix_and_skips_later_phases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import_stim()
    controlled = _ControlledDeadline(limit=2)
    constructed = []
    real_materialize = dem_matrices_module._materialize_signatures

    def materialize(*args: object, **kwargs: object) -> np.ndarray:
        controlled.active = True
        return real_materialize(*args, **kwargs)

    monkeypatch.setattr(dem_matrices_module, "DeadlinePoll", lambda: constructed.append(1) or controlled)
    monkeypatch.setattr(dem_matrices_module, "_materialize_signatures", materialize)
    for later_phase in ("_zero_row_count", "GF2RowSpace", "_structural_digest"):
        monkeypatch.setattr(dem_matrices_module, later_phase, _boom)

    _refused("error(0.1) D0 D1\ndetector D0\ndetector D1", "timeout", timeout_sec=1.0)
    assert (len(constructed), controlled.checks) == (1, 2)


def test_timeout_inside_shared_dem_factorization_skips_digest_without_resetting_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import_stim()
    controlled = _ControlledDeadline(limit=3)
    constructed = []

    def factor(rows: np.ndarray, *, check=None):
        assert check == controlled.check
        controlled.active = True
        return GF2RowSpace(rows, check=check)

    monkeypatch.setattr(dem_matrices_module, "DeadlinePoll", lambda: constructed.append(1) or controlled)
    monkeypatch.setattr(dem_matrices_module, "GF2RowSpace", factor)
    monkeypatch.setattr(dem_matrices_module, "_structural_digest", _boom)

    _refused(
        "error(0.1) D0 D1\ndetector D0\ndetector D1",
        "timeout",
        reduce_rows=True,
        timeout_sec=1.0,
    )
    assert (len(constructed), controlled.checks) == (1, 3)


def test_deadline_signature_materialization_is_batched_and_exact() -> None:
    deadline = SimpleNamespace(deadline=1.0, checks=0)
    deadline.check = lambda: setattr(deadline, "checks", deadline.checks + 1)
    rows, columns = 257, 4100
    signatures = [tuple(sorted({column % rows, (column * 17 + 3) % rows})) for column in range(columns)]
    materialized = dem_matrices_module._materialize_signatures(
        signatures, rows=rows, columns=columns, deadline=deadline
    )
    expected = np.zeros((rows, columns), dtype=np.uint8)
    for column, signature in enumerate(signatures):
        expected[np.asarray(signature, dtype=np.intp), column] = 1

    np.testing.assert_array_equal(materialized, expected)
    assert deadline.checks >= 5


@pytest.mark.parametrize(
    "invalid_kwargs",
    [{"coordinate_filter": object()}, {"detector_indices": [2]}, {"chromobius_basis": "Y"}],
)
def test_invalid_selection_fails_before_reading_the_model(invalid_kwargs: dict[str, object]) -> None:
    dem = _duck(detectors=1, module="stim.fake", flattened=_boom)
    with pytest.raises((TypeError, ValueError)):
        _run(dem, **invalid_kwargs)


@pytest.mark.medium
def test_retained_zero_effect_provenance_is_charged_before_materialization() -> None:
    repetitions = 20_000
    text = f"repeat {repetitions} {{\nerror(0.1) L0\n}}"
    kwargs = {"drop_zero_probability": False, "drop_zero_effects": False, "reduce_rows": False}
    _refused(
        text,
        "max_working_bytes",
        duplicate_semantics="effect-parity",
        budget=DemPreprocessBudget(max_working_bytes=1 << 20),
        **kwargs,
    )
    prepared = _prepare(text, budget=DemPreprocessBudget(max_working_bytes=8 << 20), **kwargs)
    assert prepared.matrix.shape == (0, 1)
    assert prepared.report.working_bytes_estimate >= repetitions * 96


def test_zero_and_dependent_nonzero_rows_are_reported_separately() -> None:
    text = "error(0.1) D0 D1\ndetector D2"
    reduced = _run(text, reduce_rows=True).report
    assert (reduced.rows_before_reduction, reduced.zero_rows_before_reduction, reduced.rank) == (3, 1, 1)
    assert (reduced.redundant_rows_removed, reduced.dependent_nonzero_rows_removed) == (2, 1)
    raw = _run(text, reduce_rows=False).report
    assert (raw.zero_rows_before_reduction, raw.rank) == (1, None)
    assert raw.redundant_rows_removed == raw.dependent_nonzero_rows_removed == 0


def test_output_budget_fails_before_dense_matrix_materialization() -> None:
    stim = import_stim()
    dem = stim.DetectorErrorModel("error(0.1) D0")
    with pytest.raises(DemPreprocessLimitError, match="max_output_bytes=1") as raised:
        prepare_dem_code_matrix(
            dem,
            row_scope="detectors",
            duplicate_semantics="mechanisms",
            budget=DemPreprocessBudget(max_output_bytes=1),
        )
    assert raised.value.reason == "max_output_bytes"


@pytest.mark.parametrize(
    ("text", "kwargs", "policy", "probabilities"),
    [
        ("error(0.1) D0", {"duplicate_semantics": "mechanisms"}, "project", [0.1]),
        (
            "error(0.2) D1\nerror(0.3) D0 D1\ndetector(0, 0, 0, 0) D0\ndetector(0, 0, 0, 3) D1",
            {"duplicate_semantics": "effect-parity", "chromobius_basis": "Z", "reduce_rows": False},
            "closed",
            [0.2],
        ),
    ],
    ids=["unfiltered", "filtered-defaults-to-closed"],
)
def test_circuit_helper_builds_an_undecomposed_dem(text: str, kwargs: dict, policy: str, probabilities) -> None:
    dem = import_stim().DetectorErrorModel(text)
    calls: list[bool] = []

    def detector_error_model(*, decompose_errors: bool):
        calls.append(decompose_errors)
        return dem

    prepared = prepare_dem_code_matrix(
        SimpleNamespace(detector_error_model=detector_error_model), row_scope="detectors", **kwargs
    )
    assert calls == [False]
    assert prepared.report.boundary_policy == policy
    np.testing.assert_array_equal(prepared.matrix, [[1]])
    np.testing.assert_allclose(prepared.probabilities, probabilities)


@pytest.mark.parametrize(
    ("build", "error", "match"),
    [
        (lambda: DetectorCoordinateFilter(axis=True, minimum=0), TypeError, "axis"),
        (lambda: DetectorCoordinateFilter(axis=0), ValueError, "must define"),
        (lambda: DetectorCoordinateFilter(axis=0, allowed_values=(float("nan"),)), ValueError, "finite"),
        (lambda: DetectorCoordinateFilter(axis=0, allowed_values=(1, 1)), ValueError, "duplicates"),
        (lambda: DetectorCoordinateFilter(axis=0, minimum=2, maximum=1), ValueError, "must not exceed"),
        (lambda: DetectorCoordinateFilter(axis=0, allowed_values=("1",)), TypeError, "allowed_values"),
        (lambda: DetectorCoordinateFilter(axis=0, minimum=True), TypeError, "minimum"),
        (lambda: chromobius_coordinate_filter("Y"), ValueError, "must be 'X' or 'Z'"),
        (lambda: DemPreprocessBudget(max_errors=1.0), TypeError, "max_errors"),
        (lambda: DemPreprocessBudget(max_errors=True), TypeError, "max_errors"),
        (
            lambda: prepare_dem_code_matrix(
                SimpleNamespace(detector_error_model=_boom), row_scope=object(), duplicate_semantics="mechanisms"
            ),
            TypeError,
            "row_scope",
        ),
    ],
)
def test_public_controls_reject_invalid_or_lossy_values(build, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        build()


@pytest.mark.parametrize("field", ["row_scope", "duplicate_semantics", "boundary_policy", "chromobius_basis"])
def test_string_like_controls_fail_before_input_access(field: str) -> None:
    class LooksValid:
        def __init__(self, token: str) -> None:
            self.token = token

        def __str__(self) -> str:
            return self.token

    tokens = {
        "row_scope": "detectors",
        "duplicate_semantics": "mechanisms",
        "boundary_policy": "project",
        "chromobius_basis": "X",
    }
    kwargs = {"row_scope": "detectors", "duplicate_semantics": "mechanisms", field: LooksValid(tokens[field])}
    with pytest.raises(TypeError):
        prepare_dem_code_matrix(_duck(num_detectors=property(_boom)), **kwargs)  # type: ignore[arg-type]


def test_chromobius_filter_matches_reference_inclusive_coordinate_ranges() -> None:
    x_filter = chromobius_coordinate_filter("X")
    z_filter = chromobius_coordinate_filter("Z")

    assert x_filter.matches(0, (0.0, 0.0, 0.0, 0.5))
    assert x_filter.matches(0, (0.0, 0.0, 0.0, 2.0))
    assert not x_filter.matches(0, (0.0, 0.0, 0.0, 2.5))
    assert z_filter.matches(0, (0.0, 0.0, 0.0, 4.5))
    assert not z_filter.matches(0, (0.0, 0.0, 0.0, 2.5))
    with pytest.raises(ValueError, match="finite"):
        x_filter.matches(0, (0.0, 0.0, 0.0, float("nan")))
    with pytest.raises(TypeError, match="finite real"):
        x_filter.matches(0, (0.0, 0.0, 0.0, True))


def _prepare_dem(
    text: str,
    *,
    row_scope: str = "detectors",
    duplicate_semantics: str = "mechanisms",
    **options: object,
):
    stim = pytest.importorskip("stim")
    return prepare_dem_code_matrix(
        stim.DetectorErrorModel(text),
        row_scope=row_scope,
        duplicate_semantics=duplicate_semantics,
        **options,
    )


def test_exact_finder_returns_prior_aware_right_to_left_map_and_apply_is_canonical() -> None:
    left = _prepare_dem(
        """
        error(0.1) D0
        error(0.2) D1
        error(0.3) D0 D1
        """
    )
    right = _prepare_dem(
        """
        error(0.3) D0 D1
        error(0.1) D0
        error(0.2) D1
        """
    )

    result = find_dem_isomorphism(left, right)

    assert result["isomorphic"] is True
    assert result["search_complete"] is True
    assert result["reason"] == result["certificate"]["reason"]
    assert result["method"] == "prior-colored-invariant-incidence"
    assert result["permutation_right_to_left"] == [2, 0, 1]
    assert result["permutation_left_to_right"] == [1, 2, 0]
    permutation = np.asarray(result["permutation_right_to_left"], dtype=np.int64)
    np.testing.assert_array_equal(right.probabilities, left.probabilities[permutation])
    assert result["validation"]["valid"] is True
    assert result["probabilities_match"] is True
    assert result["probability_multisets_match"] is True
    assert result["full_prepared_dem_prior_isomorphism_certified"] is True
    assert result["certificate"]["full_prepared_dem_prior_isomorphism_certified"] is True
    assert result["full_dem_isomorphism_certified"] is False
    assert result["certificate"]["full_dem_isomorphism_certified"] is False

    applied = apply_dem_column_permutation(left, permutation)
    expected_basis, _ = gf2_rref_basis(left.matrix[:, permutation])
    np.testing.assert_array_equal(applied.matrix, expected_basis)
    np.testing.assert_array_equal(applied.probabilities, right.probabilities)
    assert [applied.source_group(i).tolist() for i in range(3)] == [[2], [0], [1]]
    assert validate_dem_isomorphism(applied, right, [0, 1, 2])["valid"] is True
    assert applied.report.rows_reduced is True
    assert applied.report.rank == applied.matrix.shape[0]
    assert applied.report.structural_sha256 != left.report.structural_sha256
    for array in (
        applied.matrix,
        applied.detector_matrix,
        applied.probabilities,
        applied.source_offsets,
        applied.source_indices,
    ):
        assert array.flags.writeable is False


def test_finder_searches_the_structural_coset_instead_of_testing_identity_only() -> None:
    left = _prepare_dem("error(0.1) D0\nerror(0.2) D1")
    right = _prepare_dem("error(0.2) D0\nerror(0.1) D1")

    identity = validate_dem_isomorphism(left, right, [0, 1])
    result = find_dem_isomorphism(left, right)

    # Both binary codes are the full ambient space, so identity is structural,
    # but only another member of the structural isomorphism coset maps priors.
    assert identity["structural_isomorphism"] is True
    assert identity["probabilities_match"] is False
    assert result["isomorphic"] is True
    assert result["method"] == "analytic-trivial-rowspaces"
    assert result["permutation_right_to_left"] == [1, 0]
    assert result["validation"]["valid"] is True


def test_structural_isomorphism_and_prior_compatibility_are_reported_separately() -> None:
    left = _prepare_dem("error(0.1) D0\nerror(0.2) D1")
    right = _prepare_dem("error(0.1) D0\nerror(0.3) D1")

    validation = validate_dem_isomorphism(left, right, [0, 1])
    result = find_dem_isomorphism(left, right)

    assert validation["structural_isomorphism"] is True
    assert validation["probabilities_match"] is False
    assert validation["probability_multisets_match"] is False
    assert validation["valid"] is False
    assert result["isomorphic"] is False
    assert result["negative_result_certified"] is True
    assert result["structural_isomorphism"] is None
    assert result["probabilities_match"] is False
    assert result["probability_multisets_match"] is False
    assert result["certificate"]["full_dem_isomorphism_certified"] is False


def test_supplied_map_probability_tolerance_is_symmetric() -> None:
    left = _prepare_dem("error(0.1) D0")
    right = _prepare_dem("error(0.1005) D0")

    exact = validate_dem_isomorphism(left, right, [0])
    approximate = validate_dem_isomorphism(left, right, [0], probability_atol=0.001)

    assert exact["structural_isomorphism"] is True
    assert exact["probabilities_match"] is False
    assert exact["probabilities_match_exact"] is False
    assert approximate["probabilities_match"] is True
    assert approximate["probabilities_match_exact"] is False
    assert approximate["valid"] is True
    assert approximate["full_prepared_dem_prior_isomorphism_certified"] is True
    assert approximate["probability_multisets_match"] is True
    assert approximate["probability_comparison"]["semantics"] == "symmetric-isclose"
    with pytest.raises(ValueError, match="bijection"):
        validate_dem_isomorphism(
            _prepare_dem("error(0.1) D0\nerror(0.2) D1"),
            _prepare_dem("error(0.1) D0\nerror(0.2) D1"),
            [0, 0],
        )


def test_joint_and_separately_preserved_detector_observable_scopes_differ() -> None:
    left = _prepare_dem(
        "error(0.1) D0\nerror(0.2) L0",
        row_scope="detectors-and-observables",
    )
    right = _prepare_dem(
        "error(0.1) D0\nerror(0.2) D0 L0",
        row_scope="detectors-and-observables",
    )

    joint = find_dem_isomorphism(left, right)
    separate = find_dem_isomorphism(
        left,
        right,
        preservation="detector-and-observable-rowspaces",
    )

    assert joint["isomorphic"] is True
    assert joint["certificate"]["scope"] == "prepared-rowspace-and-column-priors"
    assert separate["isomorphic"] is False
    assert separate["negative_result_certified"] is True
    assert separate["structural_isomorphism"] is False
    assert separate["probabilities_match"] is None
    assert separate["probability_multisets_match"] is True
    assert separate["certificate"]["scope"].startswith("separate-detector-observable-rowspaces")


def test_scope_compatibility_and_declared_metadata_are_disclosed_not_conflated() -> None:
    dem_text = "error(0.1) D0\nerror(0.2) D1"
    mechanisms = _prepare_dem(dem_text, duplicate_semantics="mechanisms")
    merged_effects = _prepare_dem(dem_text, duplicate_semantics="effect-parity")

    incompatible = find_dem_isomorphism(mechanisms, merged_effects)

    assert incompatible["isomorphic"] is None
    assert incompatible["status"] == "incompatible"
    assert incompatible["reason"]
    assert incompatible["scope_comparison"]["same_duplicate_semantics"] is False
    assert incompatible["probabilities_match"] is None

    left = _prepare_dem("error(0.1) D0")
    right = _prepare_dem("error(0.1) D0\ndetector D1")
    compatible = find_dem_isomorphism(left, right)

    assert compatible["isomorphic"] is True
    detector_counts = compatible["scope_comparison"]["declared_metadata"]["source_detectors"]
    assert detector_counts == {"left": 1, "right": 2, "equal": False}
    assert compatible["scope_comparison"]["declared_metadata_constrains_isomorphism"] is False
    assert compatible["full_dem_isomorphism_certified"] is False


def test_signed_zero_priors_are_exactly_equal_numeric_colors() -> None:
    left = _prepare_dem("error(-0) D0", drop_zero_probability=False)
    right = _prepare_dem("error(0) D0", drop_zero_probability=False)

    assert np.signbit(left.probabilities[0])
    assert not np.signbit(right.probabilities[0])
    result = find_dem_isomorphism(left, right)
    validation = validate_dem_isomorphism(left, right, [0])

    assert result["isomorphic"] is True
    assert result["probabilities_match"] is True
    assert validation["valid"] is True


def test_reordered_effect_parity_duplicates_match_exactly() -> None:
    priors = [0.06718212205620061, 0.42371686846861634, 0.381887309488307]
    left = _prepare_dem(
        "\n".join(f"error({probability!r}) D0" for probability in priors),
        duplicate_semantics="effect-parity",
    )
    right = _prepare_dem(
        "\n".join(f"error({probability!r}) D0" for probability in reversed(priors)),
        duplicate_semantics="effect-parity",
    )

    np.testing.assert_array_equal(left.probabilities, right.probabilities)
    result = find_dem_isomorphism(left, right)
    assert result["isomorphic"] is True
    assert result["method"] == "analytic-identity-map"


def _memory(stim, *, distance: int, rounds: int, measure_flip: float = 0.001):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=0.001,
        before_measure_flip_probability=measure_flip,
        after_reset_flip_probability=0.001,
    )


def _detector_records(stim, circuit) -> list[frozenset[int]]:
    detectors: list[frozenset[int]] = []
    measured = 0
    for instruction in circuit.flattened():
        if instruction.name == "DETECTOR":
            detectors.append(frozenset(measured + target.value for target in instruction.targets_copy()))
        else:
            single = stim.Circuit()
            single.append(instruction)
            measured += single.num_measurements
    return detectors


def _with_detectors(stim, circuit, detectors: list[frozenset[int]]):
    out = stim.Circuit()
    for instruction in circuit.flattened():
        if instruction.name != "DETECTOR":
            out.append(instruction)
    for records in detectors:
        out.append("DETECTOR", [stim.target_rec(record - circuit.num_measurements) for record in sorted(records)])
    return out


def _xor_chain_annotation(stim, circuit):
    """New detector i is old detector k XOR old detector k+1 (k = n-1-i), an invertible change of basis."""
    old = _detector_records(stim, circuit)
    n = len(old)
    return _with_detectors(
        stim, circuit, [old[k] ^ (old[k + 1] if k + 1 < n else frozenset()) for k in reversed(range(n))]
    )


_JOINT = {"row_scope": "detectors-and-observables", "duplicate_semantics": "effect-parity", "reduce_rows": False}


def test_default_prior_tolerance_absorbs_another_merge_order() -> None:
    stim = import_stim()
    circuit = _memory(stim, distance=3, rounds=3)
    records = _detector_records(stim, circuit)
    kept = list(range(0, len(records), 2))
    options = {"row_scope": "detectors", "duplicate_semantics": "effect-parity", "reduce_rows": False}
    # Projecting the other detectors away merges the mechanisms they told apart in this
    # module's order; annotating only the kept detectors lets Stim merge them in its own.
    left = prepare_dem_code_matrix(circuit, detector_indices=kept, boundary_policy="project", **options)
    right = prepare_dem_code_matrix(_with_detectors(stim, circuit, [records[k] for k in kept]), **options)
    left_priors, right_priors = np.sort(left.probabilities), np.sort(right.probabilities)
    assert not np.array_equal(left_priors, right_priors)
    assert np.allclose(left_priors, right_priors, rtol=1e-15, atol=0.0)

    found = find_dem_isomorphism(left, right)

    assert found["isomorphic"] is True
    assert found["search_complete"] is True
    assert found["validation"]["valid"] is True
    assert found["probability_comparison"] == {
        "semantics": "symmetric-isclose",
        "atol": 0.0,
        "rtol": 1e-12,
        "formula": "abs(a-b) <= atol + rtol*max(abs(a),abs(b))",
    }
    permutation = found["permutation_right_to_left"]
    assert autkit.validate_code_isomorphism(left, right, permutation, kind="dem")
    assert not autkit.validate_code_isomorphism(left, right, permutation, kind="dem", probability_rtol=0.0)
    exact = autkit.find_code_isomorphism(left, right, kind="dem", probability_rtol=0.0)
    assert exact["isomorphic"] is False
    assert exact["method"] == "analytic-prior-multiset-mismatch"


def test_priors_apart_beyond_tolerance_are_a_certified_prior_negative_only() -> None:
    left = _prepare_dem("error(0.1) D0\nerror(0.2) D1\nerror(0.3) D0 D1")
    right = _prepare_dem("error(0.1001) D0\nerror(0.2) D1\nerror(0.3) D0 D1")

    result = find_dem_isomorphism(left, right)

    assert result["isomorphic"] is False
    assert result["negative_result_certified"] is True
    assert result["method"] == "analytic-prior-multiset-mismatch"
    assert "within tolerance" in result["reason"]
    # Only the priors were compared: the structure is not claimed either way.
    assert result["structural_isomorphism"] is None
    assert find_dem_isomorphism(left, right, probability_rtol=1e-2)["isomorphic"] is True


def test_prior_chain_longer_than_the_tolerance_raises() -> None:
    priors = [0.1, 0.1 * (1 + 0.8e-12), 0.1 * (1 + 1.6e-12)]
    text = "\n".join(f"error({prior!r}) D{index}" for index, prior in enumerate(priors))
    left = _prepare_dem(text)
    right = _prepare_dem(text)

    with pytest.raises(ValueError, match="chain"):
        find_dem_isomorphism(left, right, probability_rtol=1e-12)
    # Each pair is checked on its own, so the validator only withholds the class comparison.
    validation = validate_dem_isomorphism(left, right, [0, 1, 2])
    assert validation["valid"] is True
    assert validation["probability_multisets_match"] is None
    assert find_dem_isomorphism(left, right, probability_rtol=0.0)["isomorphic"] is True


def test_circuit_classes_decide_a_reannotated_surface_code_memory() -> None:
    stim = import_stim()
    circuit = _memory(stim, distance=3, rounds=3)
    left = prepare_dem_code_matrix(circuit, **_JOINT)
    right = prepare_dem_code_matrix(_xor_chain_annotation(stim, circuit), **_JOINT)
    assert left.detector_matrix.shape[0] == 24

    result = find_dem_isomorphism(left, right, preservation="detector-and-observable-rowspaces")

    assert result["isomorphic"] is True
    assert result["validation"]["valid"] is True
    detector_family, observable_family = result["graph"]["family_representations"]["left"]
    assert detector_family["representation"] == "circuit-classes"
    assert detector_family["circuit_classes"] == [{"size": 3, "circuits": 842}]
    assert observable_family["representation"] == "rowspace"


def test_shuffled_priors_on_the_same_structure_are_a_certified_graph_negative() -> None:
    stim = import_stim()
    dem = _memory(stim, distance=3, rounds=3).detector_error_model(decompose_errors=False)
    errors = [instruction for instruction in dem.flattened() if instruction.type == "error"]
    priors = np.random.default_rng(3).permutation([instruction.args_copy()[0] for instruction in errors])
    shuffled = stim.DetectorErrorModel()
    for instruction in dem.flattened():
        if instruction.type != "error":
            shuffled.append(instruction)
    for instruction, prior in zip(errors, priors, strict=True):
        shuffled.append("error", float(prior), instruction.targets_copy())
    left = prepare_dem_code_matrix(dem, **_JOINT)
    right = prepare_dem_code_matrix(shuffled, **_JOINT)

    result = find_dem_isomorphism(left, right)

    assert result["isomorphic"] is False
    assert result["negative_result_certified"] is True
    assert result["method"] == "prior-colored-invariant-incidence"
    assert result["probability_multisets_match"] is True


def test_different_circuit_classes_are_a_certified_structural_negative() -> None:
    boundary = "\n".join(f"error(0.1) D{index}" for index in range(5))
    # With the boundary, a 5-cycle of detectors closes 5 loops of 3 mechanisms;
    # a 4-edge path closes 4, and the mechanism D0 D1 D2 two more.
    left = _prepare_dem(boundary + "\n" + "\n".join(f"error(0.1) D{i} D{(i + 1) % 5}" for i in range(5)))
    right = _prepare_dem(
        boundary + "\n" + "\n".join(f"error(0.1) D{i} D{i + 1}" for i in range(4)) + "\nerror(0.1) D0 D1 D2"
    )

    result = find_dem_isomorphism(left, right)

    assert result["isomorphic"] is False
    assert result["negative_result_certified"] is True
    assert result["structural_isomorphism"] is False
    assert result["method"] == "analytic-circuit-class-mismatch"
    assert "size 3 has 5 and 6 circuits" in result["reason"]


@pytest.mark.medium
def test_distance_five_memory_is_decided() -> None:
    # No deadline: the two decisions take about 8 s together, so a loaded machine would otherwise decide the test.
    stim = import_stim()
    circuit = _memory(stim, distance=5, rounds=5)
    left = prepare_dem_code_matrix(circuit, **_JOINT)
    right = prepare_dem_code_matrix(_xor_chain_annotation(stim, circuit), **_JOINT)
    other = prepare_dem_code_matrix(_memory(stim, distance=5, rounds=5, measure_flip=0.002), **_JOINT)
    options = {"kind": "dem", "preservation": "detector-and-observable-rowspaces", "timeout_sec": None}

    found = autkit.find_code_isomorphism(left, right, **options)
    different = autkit.find_code_isomorphism(left, other, **options)

    assert found["isomorphic"] is True
    detector_family = found["graph"]["family_representations"]["left"][0]
    # Loops of 3 mechanisms span all but the logical direction; the 5-mechanism logical errors span it.
    assert [entry["size"] for entry in detector_family["circuit_classes"]] == [3, 5]
    assert different["isomorphic"] is False
    assert different["negative_result_certified"] is True


def test_rank_negative_has_only_a_prior_multiset_claim_without_a_mapping() -> None:
    left = _prepare_dem("error(0.1) D0\nerror(0.2) D1")
    right = _prepare_dem("error(0.1) D0\nerror(0.2) D0")

    result = find_dem_isomorphism(left, right)

    assert result["isomorphic"] is False
    assert result["structural_isomorphism"] is False
    assert result["probability_multisets_match"] is True
    assert result["probabilities_match"] is None
    assert result["permutation_right_to_left"] is None


def test_incomplete_generator_capture_is_tri_state_and_has_top_level_reason(monkeypatch) -> None:
    left = _prepare_dem("error(0.1) D0\nerror(0.2) D1\nerror(0.3) D0 D1")
    right = _prepare_dem("error(0.3) D0 D1\nerror(0.1) D0\nerror(0.2) D1")
    captured_max_generators: list[int] = []

    def incomplete_backend(*args, **kwargs):
        assert kwargs["recompute_exact_order"] is False
        captured_max_generators.append(int(kwargs["max_generators"]))
        return {
            "status": "ok",
            "generators": [],
            "generators_possibly_truncated": True,
            "generators_rejected": 0,
            "generators_validated": True,
        }

    monkeypatch.setattr("autkit.automorphism.graph_automorphism_backends.run_nauty_automorphism", incomplete_backend)
    result = find_dem_isomorphism(
        left,
        right,
        budget=DemIsomorphismBudget(max_bytes=65536),
    )

    assert captured_max_generators == [result["graph"]["max_generators_effective"]]
    assert result["graph"]["max_generators_effective"] < result["graph"]["max_generators_requested"]
    assert result["graph"]["generator_bytes_estimate"] <= 65536
    assert result["status"] == "inconclusive"
    assert result["isomorphic"] is None
    assert result["search_complete"] is False
    assert result["probabilities_match"] is None
    assert result["probability_multisets_match"] is True
    assert result["reason"] == result["certificate"]["reason"]


def test_graph_wrapper_can_skip_exact_order_recomputation_without_changing_default(monkeypatch) -> None:
    from autkit.automorphism import graph_automorphism_backends as graph_backends

    def approximate_native(*args, **kwargs):
        payload = {
            "status": "ok",
            "order": "1e100",
            "order_is_approx": True,
            "generators": [[1, 0]],
            "generators_validated": False,
        }
        return payload, True

    monkeypatch.setattr(graph_backends, "_graph_aut_nb", object())
    monkeypatch.setattr(graph_backends, "_run_native_graph_automorphism", approximate_native)

    def forbidden_recomputation(*args, **kwargs):  # pragma: no cover - assertion helper
        raise AssertionError("exact group-order recomputation unexpectedly ran")

    monkeypatch.setattr(graph_backends, "_perm_group_order_from_generators", forbidden_recomputation)
    retained = graph_backends.run_nauty_automorphism(
        2,
        [(0, 1)],
        [0, 0],
        max_generators=4,
        recompute_exact_order=False,
    )
    assert retained["order_is_approx"] is True
    assert retained["order_basis"] == "backend-token-not-recomputed"
    assert retained["generators_validated"] is True
    assert retained["generator_validation_basis"] == "python"
    assert retained["generators_rejected"] == 0

    def rejected_native(*args, **kwargs):
        payload, in_process = approximate_native(*args, **kwargs)
        payload["generators"] = [[1, 0], [0, 0]]
        return payload, in_process

    monkeypatch.setattr(graph_backends, "_run_native_graph_automorphism", rejected_native)
    monkeypatch.setattr(graph_backends, "_perm_group_order_from_generators", forbidden_recomputation)
    rejected = graph_backends.run_nauty_automorphism(
        2,
        [(0, 1)],
        [0, 0],
        max_generators=4,
    )
    assert rejected["generators_rejected"] == 1
    assert rejected["order_is_approx"] is True
    assert rejected["order_basis"] == "backend-token-generators-rejected"
    assert rejected["order_recomputation_attempted"] is False

    cap_arguments: list[tuple[int | None, int | None]] = []

    def capped_order(*args, max_work=None, max_permutation_entries=None, **kwargs):
        cap_arguments.append((max_work, max_permutation_entries))
        return 1, True

    monkeypatch.setattr(graph_backends, "_run_native_graph_automorphism", approximate_native)
    monkeypatch.setattr(graph_backends, "_perm_group_order_from_generators", capped_order)
    capped = graph_backends.run_nauty_automorphism(
        2,
        [(0, 1)],
        [0, 0],
        max_generators=4,
    )
    assert cap_arguments == [(2_000_000, 1_000_000)]
    assert capped["order_is_approx"] is True
    assert capped["order_basis"] == "backend-token-recompute-capped"
    assert capped["order_recomputation_attempted"] is True
    assert capped["order_recomputation_capped"] is True


@pytest.mark.parametrize("max_bytes", [1, 1024])
def test_memory_cap_refuses_before_graph_materialization(max_bytes: int) -> None:
    left = _prepare_dem("error(0.1) D0\nerror(0.2) D0\nerror(0.3) D1\nerror(0.4) D1")
    right = _prepare_dem("error(0.2) D0\nerror(0.1) D0\nerror(0.4) D1\nerror(0.3) D1")

    with pytest.raises(DemIsomorphismLimitError) as exc_info:
        find_dem_isomorphism(left, right, budget=DemIsomorphismBudget(max_bytes=max_bytes))

    assert exc_info.value.reason == "max_bytes"
    with pytest.raises(ValueError, match="positive"):
        DemIsomorphismBudget(max_bytes=0)


def test_near_full_rowspace_uses_equivalent_lower_rank_dual_incidence() -> None:
    left = _prepare_dem(
        """
        error(0.1) D0
        error(0.2) D1
        error(0.3) D2
        error(0.4) D3
        error(0.5) D0 D1 D2 D3
        """
    )
    right = _prepare_dem(
        """
        error(0.5) D0 D1 D2 D3
        error(0.1) D0
        error(0.2) D1
        error(0.3) D2
        error(0.4) D3
        """
    )

    result = find_dem_isomorphism(left, right)

    assert result["isomorphic"] is True
    assert result["validation"]["valid"] is True
    left_family = result["graph"]["family_representations"]["left"][0]
    assert left_family["preserved_rank"] == 4
    assert left_family["enumerated_rank"] == 1
    assert left_family["representation"] == "dual-rowspace"
    assert result["certificate"]["incidence_family_representations"] == result["graph"]["family_representations"]

    dual = gf2_kernel_basis(left.matrix, width=left.matrix.shape[1])
    for permutation in permutations(range(left.matrix.shape[1])):
        assert validate_binary_code_isomorphism(
            left.matrix, left.matrix, permutation
        ) == validate_binary_code_isomorphism(
            dual,
            dual,
            permutation,
        )

    with pytest.raises(DemIsomorphismLimitError) as exc_info:
        find_dem_isomorphism(
            left,
            right,
            budget=DemIsomorphismBudget(max_bytes=1),
        )
    assert exc_info.value.reason == "max_bytes"


def test_cheap_identity_and_rank_certificates_precede_the_memory_cap(monkeypatch) -> None:
    rank_two = _prepare_dem("error(0.1) D0\nerror(0.2) D1\nerror(0.3) D0 D1")
    rank_one = _prepare_dem("error(0.1) D0\nerror(0.2) D0\nerror(0.3) D0")

    def graph_must_not_run(*args, **kwargs):  # pragma: no cover - assertion helper
        raise AssertionError("analytic result unexpectedly invoked graph search")

    monkeypatch.setattr("autkit.automorphism.graph_automorphism_backends.run_nauty_automorphism", graph_must_not_run)
    tiny_rank_budget = DemIsomorphismBudget(max_bytes=1)

    identical = find_dem_isomorphism(rank_two, rank_two, budget=tiny_rank_budget)
    mismatch = find_dem_isomorphism(rank_two, rank_one, budget=tiny_rank_budget)

    assert identical["isomorphic"] is True
    assert identical["method"] == "analytic-identity-map"
    assert mismatch["isomorphic"] is False
    assert mismatch["method"] == "analytic-rank-mismatch"


def test_default_missing_graph_backend_is_inconclusive_but_explicit_path_raises(monkeypatch) -> None:
    left = _prepare_dem("error(0.1) D0\nerror(0.2) D1\nerror(0.3) D0 D1")
    right = _prepare_dem("error(0.3) D0 D1\nerror(0.1) D0\nerror(0.2) D1")

    def missing_backend(*args, **kwargs):
        raise FileNotFoundError("test backend missing")

    monkeypatch.setattr("autkit.automorphism.graph_automorphism_backends.run_nauty_automorphism", missing_backend)
    result = find_dem_isomorphism(left, right)

    assert result["isomorphic"] is None
    assert result["status"] == "inconclusive"
    assert "backend unavailable" in result["reason"]
    assert result["probabilities_match"] is None
    assert result["probability_multisets_match"] is True
    with pytest.raises(FileNotFoundError, match="test backend missing"):
        find_dem_isomorphism(left, right, graph_aut_bin="/definitely/missing/graph_aut")


def test_manually_malformed_prepared_arrays_are_rejected_without_numeric_coercion() -> None:
    prepared = _prepare_dem("error(0.1) D0")
    bad_offsets = np.asarray([0.0, 1.0], dtype=np.float64)
    bad_offsets.setflags(write=False)
    malformed = replace(prepared, source_offsets=bad_offsets)

    with pytest.raises(TypeError, match=r"source_offsets must have dtype int64"):
        validate_dem_isomorphism(malformed, prepared, [0])
    with pytest.raises(TypeError, match=r"source_offsets must have dtype int64"):
        apply_dem_column_permutation(malformed, [0])


def test_apply_preserves_unreduced_row_presentation_and_reduces_component_basis() -> None:
    prepared = _prepare_dem(
        "error(0.1) D0 D2\nerror(0.2) D1 D2",
        reduce_rows=False,
    )
    permutation = np.array([1, 0], dtype=np.int64)

    applied = apply_dem_column_permutation(prepared, permutation)
    expected_raw = prepared.matrix[:, permutation]
    expected_basis, _ = gf2_rref_basis(expected_raw)

    np.testing.assert_array_equal(applied.matrix, expected_raw)
    np.testing.assert_array_equal(applied.detector_matrix, expected_basis)
    np.testing.assert_array_equal(applied.probabilities, [0.2, 0.1])
    assert applied.report.rows_reduced is False
    assert applied.report.output_rows == 3
    assert applied.report.rank is None


CIRCUITS = REPO_CODES / "circuits"


@pytest.mark.medium
@pytest.mark.parametrize(
    ("family", "semantics", "row_scope", "mode", "shape", "order"),
    [
        ("surface_d3", "effect-parity", "detectors", "all", (24, 221), "2"),
        ("surface_d3", "effect-parity", "detectors", "single", (16, 55), "2"),
        ("color_midout_d3", "effect-parity", "detectors", "all", (12, 122), "1024"),
        ("color_midout_d3", "effect-parity", "detectors", "single", (8, 25), "16"),
        ("color_midout_d3", "effect-parity", "detectors-and-observables", "all", (13, 143), "16"),
        ("color_midout_d3", "effect-parity", "detectors-and-observables", "single", (9, 33), "2"),
        ("color_midout_d3", "mechanisms", "detectors", "all", (12, 143), "33554432"),
        ("color_midout_d3", "mechanisms", "detectors", "single", (8, 33), "1024"),
        ("color_midout_d3", "mechanisms", "detectors-and-observables", "all", (13, 143), "16"),
        ("color_superdense_d3", "effect-parity", "detectors", "all", (18, 358), "4"),
        ("color_superdense_d3", "effect-parity", "detectors", "single", (12, 70), "1"),
    ],
)
def test_bounded_corpus_families_have_certified_detector_group_orders(
    family: str, semantics: str, row_scope: str, mode: str, shape: tuple[int, int], order: str
) -> None:
    stim = pytest.importorskip("stim")
    path = CIRCUITS / family / "circuit.stim"
    circuit = stim.Circuit.from_file(str(path))
    extra: dict[str, object] = {}
    if mode == "single":
        extra.update(chromobius_basis="auto", boundary_policy="closed")
    prepared = prepare_dem_code_matrix(
        circuit,
        row_scope=row_scope,
        duplicate_semantics=semantics,
        reduce_rows=True,
        **extra,
    )

    result = autkit.find_code_automorphisms(
        prepared.matrix,
        kind="classical",
        backend="traces",
        exact=True,
        threads=1,
    )

    assert prepared.matrix.shape == shape
    assert result["status"] == "ok"
    assert result["automorphisms"]["order"] == order
    assert result["automorphisms"]["certificate"]["full_code_automorphism_certified"] is True


@pytest.mark.medium
@pytest.mark.parametrize("mode", ["all", "single"])
@pytest.mark.parametrize(
    ("method", "cc_walk"),
    [
        ("random-ge", False),
        ("random-ge", True),
        ("stern", False),
        ("stern", True),
    ],
)
def test_all_low_weight_lanes_span_the_rank_of_the_dem_matrix(
    mode: str,
    method: str,
    cc_walk: bool,
) -> None:
    extra = {"chromobius_basis": "auto", "boundary_policy": "closed"} if mode == "single" else {}
    circuit = pytest.importorskip("stim").Circuit.from_file(str(CIRCUITS / "color_midout_d3" / "circuit.stim"))
    matrix = prepare_dem_code_matrix(
        circuit, row_scope="detectors", duplicate_semantics="effect-parity", reduce_rows=True, **extra
    ).matrix
    kwargs: dict[str, object] = {
        "low_weight_method": method,
        "seed": 7,
        "threads": 1,
        "trials": 256,
        "stab_trials": 32,
        "stab_target": 0,
        "max_exhaustive_rows": 0,
        "max_vectors": 10_000,
        "memory_budget_mb": 512,
        "low_weight_timeout_sec": 30,
        "low_weight_class_count": 0,
    }
    if cc_walk:
        kwargs["low_weight_params"] = {"geUpdate": "cc1"}
    payload, vectors = autkit.find_low_weight_codewords(matrix, **kwargs)
    vectors = np.asarray(vectors, dtype=np.uint8)

    assert payload["status"] == "ok"
    assert GF2RowSpace(vectors).rank == payload["rank_support_span_rank"] == GF2RowSpace(matrix).rank
    if cc_walk and method == "random-ge":
        assert "cc1" in str(payload["method"])
    if cc_walk and method == "stern":
        assert payload["stern_cc_walk_used"] is True


def test_merged_duplicate_priors_do_not_depend_on_line_order() -> None:
    """Every ordering of the duplicate lines merges to the same bit-identical prior."""
    stim = import_stim()
    duplicates = ["error(0.000123) D0 D1", "error(0.002457) D0 D1", "error(0.001789) D0 D1"]
    rest = ["error(0.01) D1 D2", "error(0.02) D2"]
    outcomes = set()
    for ordering in permutations(duplicates):
        prepared = prepare_dem_code_matrix(
            stim.DetectorErrorModel("\n".join([*ordering, *rest])),
            row_scope="detectors",
            duplicate_semantics="effect-parity",
            reduce_rows=False,
        )
        columns = prepared.detector_matrix.T.tolist()
        outcomes.add(tuple(sorted(zip(map(tuple, columns), prepared.probabilities.tolist(), strict=True))))
    assert len(outcomes) == 1


def _two_models():
    dem = "error(0.01) D0 D1\nerror(0.02) D1 D2\nerror(0.03) D2"
    return _run(dem), _run(dem, row_scope="detectors-and-observables")


def test_dem_isomorphism_options_follow_the_kind() -> None:
    detectors, joint = _two_models()
    with pytest.raises(ValueError, match="preservation"):
        autkit.validate_code_isomorphism(detectors, detectors, [0, 1, 2], kind="dem", preservation="")
    for option in ({"max_enumeration_rank": 4}, {"max_invariant_bytes": 1 << 20}):
        with pytest.raises(ValueError, match="apply to kind='classical'"):
            autkit.find_code_isomorphism(detectors, detectors, kind="dem", **option)
    with pytest.raises(ValueError, match="apply to kind='dem'"):
        autkit.find_code_isomorphism(
            np.eye(3, dtype=np.int8), np.eye(3, dtype=np.int8), preservation="prepared-rowspace"
        )


def test_a_malformed_dem_map_raises_before_the_scope_comparison() -> None:
    detectors, joint = _two_models()
    assert autkit.validate_code_isomorphism(detectors, joint, [0, 1, 2], kind="dem") is False
    for malformed in ([0, 1], [0, 0, 1], [0, 1, 3]):
        with pytest.raises(ValueError):
            autkit.validate_code_isomorphism(detectors, joint, malformed, kind="dem")


def _repeated_columns_dem(sizes: list[int], *, order: np.ndarray | None = None):
    lines = [f"error({0.01 * (k + 1)!r}) D{k}" for k, size in enumerate(sizes) for _ in range(size)]
    if order is not None:
        lines = [lines[int(i)] for i in order]
    return _prepare_dem("\n".join(lines))


def test_parallel_columns_are_hubs_not_pairs() -> None:
    """Ten distinct columns twenty times each: 10 hub vertices and 200 edges, not 1900 pair circuits."""
    left = _repeated_columns_dem([20] * 10)
    right = _repeated_columns_dem([20] * 10, order=np.random.default_rng(1).permutation(200))

    result = find_dem_isomorphism(left, right)

    assert result["isomorphic"] is True and result["validation"]["valid"] is True
    family = result["graph"]["family_representations"]["left"][0]
    assert family["representation"] == "circuit-classes"
    assert family["circuit_classes"] == []
    assert (family["parallel_column_classes"], family["parallel_columns"]) == (10, 200)
    # Per side: 200 columns and 10 hubs, joined by 200 membership edges.
    assert result["graph"]["union_vertices"] == 2 * 210 + 2
    assert result["graph"]["union_edges"] == 2 * 200 + 2 * 210


def test_parallel_classes_of_other_sizes_are_a_certified_negative() -> None:
    left = _repeated_columns_dem([20] * 10)
    right = _prepare_dem(
        "\n".join([f"error({0.01 * (k + 1)!r}) D{k if k or j < 19 else 1}" for k in range(10) for j in range(20)])
    )

    result = find_dem_isomorphism(left, right)

    assert result["isomorphic"] is False
    assert result["negative_result_certified"] is True
    assert result["method"] == "analytic-circuit-class-mismatch"
    assert "parallel column classes" in result["reason"]


def test_duplicated_mechanisms_keep_the_quotient_circuit_classes() -> None:
    """Each mechanism twice: the loops of 3 are found on the quotient, the duplicates become hubs."""
    stim = import_stim()
    circuit = _memory(stim, distance=3, rounds=3)

    def duplicated(source):
        out = stim.DetectorErrorModel()
        for instruction in source.detector_error_model(decompose_errors=False).flattened():
            for _ in range(2 if instruction.type == "error" else 1):
                out.append(instruction)
        return prepare_dem_code_matrix(out, row_scope="detectors", duplicate_semantics="mechanisms", reduce_rows=False)

    left, right = duplicated(circuit), duplicated(_xor_chain_annotation(stim, circuit))
    result = find_dem_isomorphism(left, right)

    assert result["isomorphic"] is True and result["validation"]["valid"] is True
    family = result["graph"]["family_representations"]["left"][0]
    assert family["circuit_classes"] == [{"size": 3, "circuits": 842}]
    assert family["parallel_column_classes"] == left.matrix.shape[1] // 2


def test_circuit_scan_admits_its_index_against_max_bytes() -> None:
    from autkit.quantum._circuit_classes import CircuitClassScan

    repeated = np.repeat(np.eye(10, dtype=np.uint8), 20, axis=1)
    with pytest.raises(DemIsomorphismLimitError) as exc_info:
        CircuitClassScan(repeated, max_bytes=4096)
    assert exc_info.value.reason == "max_bytes"
    scan = CircuitClassScan(repeated, max_bytes=1 << 16)
    assert scan.complete and scan.next_class().shape == (0, 1)
    assert np.array_equal(np.diff(scan.parallel_offsets), np.full(10, 20))
    assert scan._held_bytes() <= 1 << 16


def test_repeat_bodies_stream_exactly_like_the_flattened_model() -> None:
    stim = import_stim()
    text = """
    error(0.125) D0 L0
    repeat 5 {
        error(0.25) D0 D1
        error(0.0625) D1 D2 D1
        shift_detectors 2
        error(0.5) D1
    }
    error(0.3) D9
    """
    dem = stim.DetectorErrorModel(text)
    replayed = _run(dem, row_scope="detectors-and-observables", reduce_rows=False)
    flat = _run(dem.flattened(), row_scope="detectors-and-observables", reduce_rows=False)
    np.testing.assert_array_equal(replayed.matrix, flat.matrix)
    np.testing.assert_array_equal(replayed.probabilities, flat.probabilities)
    np.testing.assert_array_equal(replayed.source_indices, flat.source_indices)
    assert replayed.report.expanded_raw_targets == flat.report.expanded_raw_targets == 2 + 5 * 6 + 1
    _refused(dem, "max_target_visits", budget=DemPreprocessBudget(max_target_visits=20))
    _refused(dem, "max_errors", budget=DemPreprocessBudget(max_errors=16))


def _traced_peak(run) -> tuple[object, int]:
    import tracemalloc

    tracemalloc.start()
    try:
        result = run()
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_long_repeat_bodies_stream_within_the_working_budget() -> None:
    """Two repeat blocks of 9,500 shifts each are walked, not held, under a 1 MiB budget."""
    stim = import_stim()
    block = "repeat 2 {\n" + "shift_detectors 0\n" * 9_500 + "}\n"
    dem = stim.DetectorErrorModel("error(0.1) D0\n" + block + block + "detector D0")
    budget = DemPreprocessBudget(max_working_bytes=1 << 20)
    prepared, peak = _traced_peak(lambda: _run(dem, budget=budget, reduce_rows=False))
    assert prepared.report.source_errors == 1
    assert peak < 1 << 20


def test_repeat_body_of_shifts_then_an_error_runs_in_a_small_budget() -> None:
    stim = import_stim()
    body = "    shift_detectors 0\n" * 40 + "    error(0.1) D0\n"
    dem = stim.DetectorErrorModel("repeat 2 {\n" + body + "}")
    prepared = _run(dem, budget=DemPreprocessBudget(max_working_bytes=4096), reduce_rows=False)
    assert prepared.report.source_errors == 2


def test_effect_parity_repeat_of_identical_errors_runs_in_its_budget() -> None:
    """The repeat leaves the whole budget to the signature table that merges its 200 equal effects."""
    stim = import_stim()
    dem = stim.DetectorErrorModel("repeat 2 {\n" + "    error(0.1) D0\n" * 100 + "}")
    budget = DemPreprocessBudget(max_working_bytes=40_000)
    prepared = _run(dem, duplicate_semantics="effect-parity", budget=budget)
    assert prepared.report.source_errors == 200
    assert prepared.matrix.shape == (1, 1)


def test_tag_text_does_not_count_as_stim_targets() -> None:
    _run("error[a b](0.1) D0", budget=DemPreprocessBudget(max_target_visits=1))
    _refused("error[a b](0.1) D0 D0", "max_target_visits", budget=DemPreprocessBudget(max_target_visits=1))


def test_cancelling_out_of_range_detector_targets_are_rejected() -> None:
    """A pair of targets past the declared detectors is invalid even though it cancels."""
    shift = SimpleNamespace(type="shift_detectors", targets_copy=lambda: iter((1,)))
    error = _error(0.1, lambda: [_target(), _target()])
    with pytest.raises(ValueError, match="D1 is outside declared detector count 1"):
        _run(_duck(detectors=1, errors=1, instructions=lambda: [shift, error]))


def _duck_stim_targets(count: int, pulled: list[int]):
    stim = import_stim()

    def targets():
        for _ in range(count):
            pulled[0] += 1
            yield stim.target_relative_detector_id(0)

    error = SimpleNamespace(type="error", args_copy=lambda: iter((0.1,)), targets_copy=targets)
    return _duck(detectors=1, errors=1, instructions=lambda: [error])


def test_duck_targets_stream_one_at_a_time() -> None:
    """A duck-typed target list is pulled one target past the visit cap at most, and never held whole."""
    pulled = [0]
    dem = _duck_stim_targets(1024, pulled)
    _refused(dem, "max_target_visits", budget=DemPreprocessBudget(max_target_visits=1))
    assert pulled[0] == 2
    budget = DemPreprocessBudget(max_working_bytes=4096)
    prepared, peak = _traced_peak(lambda: _run(dem, budget=budget, reduce_rows=False))
    assert prepared.report.source_errors == 1
    # 1,024 target wrappers held at once take about 75 KB.
    assert peak < 40 << 10


def test_one_duck_target_runs_in_a_small_budget() -> None:
    prepared = _run(_duck_stim_targets(1, [0]), budget=DemPreprocessBudget(max_working_bytes=4096), reduce_rows=False)
    assert prepared.report.source_errors == 1


def test_a_long_target_list_is_folded_within_the_default_budget() -> None:
    """Targets are folded as they stream, so 100,001 of them fit a 1 MiB working budget."""
    stim = import_stim()
    dem = stim.DetectorErrorModel("error(0.1) " + " ".join(["D0"] * 100_001))
    prepared = _run(dem, budget=DemPreprocessBudget(max_working_bytes=1 << 20), reduce_rows=False)
    np.testing.assert_array_equal(prepared.matrix, [[1]])


def test_automatic_chromobius_selection_charges_each_parser_pass_once() -> None:
    stim = import_stim()
    errors = "".join(f"error[t{index}](0.1) D0 L0\n" for index in range(10))
    dem = stim.DetectorErrorModel("detector(0, 0, 0, 0) D0\n" + errors)
    prepared = _run(
        dem,
        duplicate_semantics="effect-parity",
        chromobius_basis="auto",
        budget=DemPreprocessBudget(max_working_bytes=8000),
    )
    assert prepared.report.source_errors == 10


def test_duck_targets_past_the_declared_detectors_are_rejected_at_the_first_one() -> None:
    pulled = [0]
    dem = _duck_stim_targets(4, pulled)
    shifted = _duck(
        detectors=1,
        errors=1,
        instructions=lambda: [SimpleNamespace(type="shift_detectors", targets_copy=lambda: iter((1,))), *dem],
    )
    with pytest.raises(ValueError, match="D1 is outside declared detector count 1"):
        _run(shifted, budget=DemPreprocessBudget(max_target_visits=1))
    assert pulled[0] == 1
