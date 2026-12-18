"""The generated low-weight default tables and the tools/ option schema agree with the Python owner."""

from __future__ import annotations

import importlib
import subprocess
import sys

import numpy as np
import pytest
from _test_paths import ROOT

from autkit.automorphism import automorphism_finder as af


@pytest.mark.parametrize(
    ("target", "path"),
    [
        ("random-ge-header", "src/cpp/core/low_weight/random_ge_defaults.hpp"),
        ("stern-header", "src/cpp/core/low_weight/stern_defaults.hpp"),
        ("parameter-doc", "docs/low_weight_params.md"),
    ],
)
def test_generated_native_defaults_match_the_python_owner(target: str, path: str) -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "generate_low_weight_defaults.py"), "--target", target, "--check"]
        + [str(ROOT / path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


# --- schema defaults: declared divergences, and what a default call applies ---

# Each member gets a different value from the Python entry points than from a
# direct CLI/binding call, deliberately; an unlisted divergence is unreviewed.
_EXPECTED_DIVERGENCES = {
    "stern": {
        "adaptive_window",
        "low_weight_class_count",
        "prune_by_best",
        "stab_trials",
        "seed_count",
        "iter_count",
        "input_rank",
        "saturation_target",
    },
    "random-ge": {"max_exhaustive_rows", "saturation_target"},
}


def _native_options():
    """The native option table, owned by ``tools/native_option_table.py`` outside the package."""
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        return importlib.import_module("native_option_table")
    finally:
        sys.path.remove(str(ROOT / "tools"))


def test_transport_default_divergences_stay_enumerated() -> None:
    """Each deliberate divergence carries a reason."""
    table = _native_options()
    for method, expected in _EXPECTED_DIVERGENCES.items():
        diverging = [field for field in table.native_option_metadata(method) if field.diverges()]
        assert {field.member for field in diverging} == expected
        assert all(field.note for field in diverging)


def test_python_defaults_named_by_the_schema_are_the_ones_a_default_call_applies() -> None:
    matrix = np.random.default_rng(7).integers(0, 2, (6, 64), dtype=np.int8)
    payload, _rows = af.find_low_weight_codewords(
        matrix, low_weight_method="stern", trials=4, threads=1, max_exhaustive_rows=0, timeout_sec=None
    )
    applied = payload["params"]
    table = _native_options()
    native_option_metadata, _SHAPE_DERIVED, _POLICY_DERIVED = (
        table.native_option_metadata,
        table._SHAPE_DERIVED,
        table._POLICY_DERIVED,
    )
    schema = {field.member: field for field in native_option_metadata("stern")}
    checked = 0
    for field in schema.values():
        if field.python_key in applied and field.python_default not in (_SHAPE_DERIVED, _POLICY_DERIVED):
            assert applied[field.python_key] == field.python_default, field.member
            checked += 1
    assert checked >= 11
    assert applied["adaptiveWindow"] is True
    for member in ("prune_by_best", "stab_trials"):
        assert applied[schema[member].python_key] != schema[member].native_default
    # Stability and its exits are opt-in on both transports.
    for member in ("stab_target", "stable_cw", "rank_aware_exit"):
        field = schema[member]
        assert applied.get(field.python_key, field.native_default) == field.python_default == field.native_default

    # `max_exhaustive_rows` is policy-derived: auto-small by default on both entry points.
    field = {f.member: f for f in native_option_metadata("random-ge")}["max_exhaustive_rows"]
    assert field.python_default == _POLICY_DERIVED
    generation, _ = af.find_low_weight_codewords(matrix, low_weight_method="random-ge", trials=4, threads=1)
    assert (generation["completion_policy"], generation["max_exhaustive_rows"]) == ("auto-small", field.native_default)
    search = af.find_automorphisms(np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0]], dtype=np.int8), threads=1)
    assert (search["completion_policy"], search["max_exhaustive_rows"]) == ("auto-small", field.native_default)
