"""Source table for low-weight option defaults and descriptions.

`generate_low_weight_defaults.py` renders the C++ default headers and
`docs/low_weight_params.md` from this table.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from autkit._defaults import DEFAULT_SEED, low_weight_timeout
from autkit.low_weight._low_weight_common import (
    RANDOM_GE_PARAM_KEYS,
    DEFAULT_LOW_WEIGHT_STAB_TARGET,
    DEFAULT_LOW_WEIGHT_STAB_TRIALS,
    EXHAUSTIVE_MAX_RANK,
)
from autkit.low_weight.method_params import (
    SATURATION_MIN_HITS_DEFAULT,
    SATURATION_MIN_HITS_MAX,
    SATURATION_MIN_HITS_MIN,
    _RANDOM_GE_LW_MODES,
    _normalized_method,
)
from autkit.low_weight.stern_ge_low_weight import STERN_GE_DEFAULT_PARAMS, STERN_LW_MODES, STERN_PARAM_KEYS

# ---------------------------------------------------------------------------
# Method parameters (docs/low_weight_params.md).
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MethodParameterField:
    """One method-parameter name, resolved default and description."""

    name: str
    default: object
    description: str


_STERN_RESOLVED_DEFAULTS: Mapping[str, object] = MappingProxyType(
    {
        "adaptiveWindow": "True unless window is set (False when free columns <= 1)",
        "autkitCompleteCombinationLimit": 0,
        "autkitCompleteRank": EXHAUSTIVE_MAX_RANK,
        "ccConfirmationBatches": 0,
        "ccRestartInterval": 0,
        "geUpdate": "uniform",
        "includeBasisRows": True,
        "inputRank": "rowspace rank",
        "saturationTarget": "0.005 without a trial budget or boundStop, else 0.0",
        "saturationMinHits": SATURATION_MIN_HITS_DEFAULT,
        "windowedHits": True,
        "pqFeasibilityBound": 0.0,
        "pruneByBest": "True if low_weight_class_count=1, else False",
        "rankAwareExit": False,
        "rigorousSampler": "off",
        "rigorousSubset": "ceil(rank / pivots per coordinate)",
        "rigorousWindow": "about log2(left list) / key bits per coordinate",
        "rigorousDeficiencyCap": 0,
        "boundTarget": 0.01,
        "boundStop": False,
        "boundDataSlack": "boundTarget / 4 (0.0025 when boundTarget is 0)",
        "uniqueTarget": 0,
        "uniqueTargetWeight": 0,
        "weightCeiling": 0,
        "weightFloor": 0,
        "weightMetric": "auto",
    }
)
_RANDOM_GE_DEFAULTS: Mapping[str, object] = MappingProxyType(
    {
        "autkitCompleteCombinationLimit": 0,
        "autkitCompleteRank": 0,
        "geUpdate": "uniform",
        "pairScan": "auto",
        "rankAwareExit": False,
        "saturationTarget": "0.005 without a trial budget or fixed_duration, else 0.0",
        "saturationMinHits": SATURATION_MIN_HITS_DEFAULT,
        "windowedHits": True,
        "uniqueTarget": 0,
        "uniqueTargetWeight": 0,
    }
)
_PARAMETER_DESCRIPTIONS: Mapping[str, str] = {
    "saturationMinHits": (
        "Minimum hits (1..255) every watched row must accumulate before `saturationTarget` stops the search; "
        "raise it when orbits may be sampled unevenly."
    ),
    "windowedHits": (
        'Count each row at most once per `geUpdate="cc1"` walk window toward saturation; '
        "set `False` only to count correlated single-step repeats."
    ),
    "saturationTarget": (
        "Likelihood-ratio threshold at which the default saturation stop ends an unbudgeted search (`0` disables it); "
        "lower it for stricter class coverage."
    ),
    "rigorousSampler": (
        'Enable exact-probability subset sampling (`"ge"` or `"stern"`) so `sampler_bound` reports a rigorous '
        "miss-probability upper bound; leave unset for faster greedy Stern."
    ),
    "rigorousSubset": (
        "Coordinate count of the elimination subset `Q` for `rigorousSampler` (`0` uses the rank-derived default); "
        "raise it when high-deficiency trials dominate."
    ),
    "rigorousWindow": (
        'Coordinate count of the zero window `L` for `rigorousSampler="stern"` (unset sizes it from the left list); '
        "widen it to cut list-match work."
    ),
    "rigorousDeficiencyCap": (
        "Skip rigorous trials whose vanishing subcode exceeds this dimension and charge their rate to the bound "
        "(`0` enumerates all); set a small positive cap when subcodes grow large."
    ),
    "boundTarget": (
        "Target miss-probability upper bound recorded in `sampler_bound` (and stopped at when `boundStop=True`); "
        "lower it for a tighter probabilistic guarantee."
    ),
    "boundStop": (
        "Stop `rigorousSampler` once its miss-probability bound reaches `boundTarget` (disabling the default "
        "saturation stop); enable it for bound-driven runs."
    ),
    "boundDataSlack": (
        "Confidence budget reserved for data-driven class-size bounds in `rigorousSampler`; "
        "set `0` to use worst-case binomial class bounds."
    ),
    "adaptiveWindow": (
        "Automatically tune Stern's redundancy window toward `windowTargetMatches`; "
        "set `False` to pin a fixed `window`."
    ),
    "autkitCompleteCombinationLimit": (
        "Maximum pivot-subset combinations for class completion above `autkitCompleteRank` (`0` disables it); "
        "set a positive cap to attempt bounded completion on larger ranks."
    ),
    "autkitCompleteRank": (
        "Maximum rowspace rank eligible for exact retained-class completion (`0` disables it); "
        "lower it to cap post-search enumeration cost."
    ),
    "ccConfirmationBatches": (
        'Independent full-RREF stable batches confirming a `geUpdate="cc1"` stability stop (`0` uses `stab_target`); '
        "lower it to reduce confirmation overhead."
    ),
    "ccRestartInterval": (
        'Pivot swaps between full re-eliminations under `geUpdate="cc1"` (`0` uses `max(64, 2 * rows)`); '
        "lower it if walks stagnate."
    ),
    "geUpdate": (
        'Elimination schedule: `"uniform"` for independent RREFs or `"cc1"` for cheaper Canteaut-Chabaud pivot '
        "walks on larger ranks."
    ),
    "includeBasisRows": (
        "Seed the generator basis rows into Stern's retained frontier; "
        "set `False` only to measure words found strictly by search."
    ),
    "inputRank": (
        "Expected rowspace rank checked by Stern planning; leave at the computed rank unless asserting a known rank."
    ),
    "iterCount": (
        "Stern evaluations per seed stream (normally set via `trials`); omit to run until the active stopping rule."
    ),
    "lowWeightTimeoutSec": (
        "Native low-weight search cutoff in seconds (`0` removes the cutoff); "
        "normally set via `low_weight_timeout_sec`."
    ),
    "memoryGuardRows": (
        "Retained-row threshold triggering heaviest-class eviction (`0` derives from the memory budget); "
        "set via `engine_options['memory_guard_rows']`."
    ),
    "p1": (
        "Pivot rows combined on the left side of Stern's two-list match; "
        "raise above `1` (with `p2`) to reach denser minimum-weight words."
    ),
    "p2": (
        "Pivot rows combined on the right side of Stern's two-list match; "
        "raise alongside `p1` when `1 + 1` splits miss target weights."
    ),
    "pairScan": (
        'Lee-Brickell (`p=2`) pair-sum pass on random-GE trials: `"auto"` runs when predicted worthwhile, '
        "`True` forces it where applicable, and `False` disables it."
    ),
    "pqFeasibilityBound": (
        "Preflight cap on estimated Stern list-match work per window (`0.0` uses `10^15`); "
        "raise it to permit larger `(p1, p2)` runs."
    ),
    "pruneByBest": (
        "Discard Stern candidates heavier than the current lightest class; "
        "override the default only to change single- versus multi-class pruning."
    ),
    "rankAwareExit": (
        "Allow an active stability stop to exit once retained classes span the rowspace; "
        "enable with positive `stab_target` for faster frontier stops."
    ),
    "stabTrials": "Evaluations per stability or saturation check batch; normally set via `stab_trials`.",
    "stableCw": "Enable stability-batch stopping (controlled via `stab_target`).",
    "uniqueTarget": (
        "Stop once `uniqueTargetWeight` holds at least this many distinct rows (`0` disables it); "
        "set with `uniqueTargetWeight` when targeting a known class size on one worker."
    ),
    "uniqueTargetWeight": "Weight class monitored by `uniqueTarget`; set it whenever `uniqueTarget` is positive.",
    "weightCeiling": (
        "Inclusive maximum search-metric weight retained (`0` is unbounded); set it to ignore heavier classes."
    ),
    "weightFloor": "Inclusive minimum search-metric weight retained; raise above `0` to skip known light words.",
    "weightMetric": (
        'Class weight metric: `"auto"` (`"hamming"` at `tb=1`, `"block-support"` at `tb>1`), '
        '`"hamming"` (refused at `tb=2`) or `"block-support"`.'
    ),
    "window": (
        "Stern redundancy-window width in bits; set explicitly (disabling `adaptiveWindow`) only to pin bucket width."
    ),
    "windowsPerEval": (
        "Redundancy windows checked per Stern elimination; raise above `1` to amortize RREF cost on wide codes."
    ),
    "windowTargetMatches": (
        "Target list-match count per window for `adaptiveWindow`; adjust it to balance collision work against RREFs."
    ),
}


def method_parameter_metadata(method: object) -> tuple[MethodParameterField, ...]:
    """Return the canonical field/default/description table for one method.

    Args:
        method: Public low-weight method selector, the exact `str` `"stern"` or
            `"random-ge"`.

    Returns:
        One row per accepted parameter key, ordered by key.

    Raises:
        ValueError: The method has no parameter schema.

    Example:
        >>> {row.name for row in method_parameter_metadata("stern")} >= {"p1", "window"}
        True
    """
    normalized = _normalized_method(method)
    if normalized in STERN_LW_MODES:
        keys = STERN_PARAM_KEYS
        # pruneByBest follows the request (on only for low_weight_class_count=1); the rule is the default.
        defaults: Mapping[str, object] = {
            **{key: value for key, value in STERN_GE_DEFAULT_PARAMS.items() if key != "pruneByBest"},
            **_STERN_RESOLVED_DEFAULTS,
        }
    elif normalized in _RANDOM_GE_LW_MODES:
        keys = RANDOM_GE_PARAM_KEYS
        defaults = _RANDOM_GE_DEFAULTS
    else:
        raise ValueError(f"no method-parameter metadata exists for low-weight method {method!r}")
    missing = sorted(set(keys).difference(_PARAMETER_DESCRIPTIONS))
    if missing:  # pragma: no cover - schema/metadata invariant
        raise RuntimeError(f"missing parameter descriptions for {normalized}: {missing}")
    return tuple(
        MethodParameterField(
            name=key,
            default=defaults[key],
            description=_PARAMETER_DESCRIPTIONS[key],
        )
        for key in sorted(keys)
    )


def render_method_parameter_markdown(method: object) -> str:
    """Render the canonical parameter table as deterministic Markdown.

    Args:
        method: Public low-weight method selector, as accepted by
            `method_parameter_metadata`.

    Returns:
        A Markdown heading plus one `| Field | Default | Description |` row
        per accepted key, ending in a newline. Pure and deterministic, so the
        docs drift test can compare it against the published page byte for
        byte.
    """
    normalized = _normalized_method(method)
    lines = [
        f"## `{normalized}` method parameters",
        "",
        "| Field | Default | Description |",
        "|---|---:|---|",
    ]
    for item in method_parameter_metadata(normalized):
        default = f"`{item.default}`" if isinstance(item.default, str) else f"`{item.default!r}`"
        description = item.description.replace("|", "\\|")
        lines.append(f"| `{item.name}` | {default} | {description} |")
    return "\n".join(lines) + "\n"


# Native declarations and parsers share these defaults, flags and lower bounds.
# python_default records the Python resolution rule.
# note describes differences and forwarding. Drift tests check each copy.

# `python_owner` values.
_PYTHON_RESOLVED = "python-resolved"  # Python always sends a resolved value.
_NATIVE_DEFAULT = "native-default"  # Python omits the knob; the native default stands.
_INTERNAL_OPTION = "internal"  # Adapter bookkeeping, not a caller-facing knob.
# `python_default` value used when the resolved value follows from the matrix.
_SHAPE_DERIVED = "shape-derived"
# `python_default` value used when the resolved value follows from a stated
# policy rather than from one number: the entry point's own default policy
# decides it, so no single integer describes what an omitting caller receives.
_POLICY_DERIVED = "policy-derived"


def _cpp_literal(value: object) -> str:
    """Return the C++ initializer spelling of one schema default."""
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int or type(value) is float:
        return repr(value)
    if type(value) is str:
        return f'"{value}"'
    raise TypeError(f"no C++ literal spelling exists for {value!r}")


@dataclass(frozen=True, slots=True)
class NativeOptionField:
    """One native option and its Python resolution rule.

    member, cpp_type and native_default describe the native declaration.
    cli_flags and minimum describe accepted command-line input.
    python_owner selects explicit resolution, native defaults or internal use.
    python_default gives a value, shape-derived rule or policy-derived rule.
    note supplies the rendered explanation.
    cpp_default_expr can name a generated native constant.

    minimum=None denotes a switch. python_key names the owning method parameter
    or public keyword. python_default is meaningful for python-resolved rows;
    shape-derived and policy-derived sentinels always count as diverging.
    """

    member: str
    cpp_type: str
    native_default: object
    cli_flags: tuple[str, ...]
    minimum: object | None
    python_owner: str
    python_default: object
    python_key: str
    note: str
    cpp_default_expr: str = ""

    def cpp_initializer(self) -> str:
        """Return the initializer text this option carries in native source."""
        return self.cpp_default_expr or _cpp_literal(self.native_default)

    def diverges(self) -> bool:
        """Return whether an omitting Python caller receives another value."""
        return self.python_owner == _PYTHON_RESOLVED and self.python_default != self.native_default


# Rows below read (member, cpp_type, native_default, cli_flags, minimum,
# python_owner, python_default, python_key, note[, cpp_default_expr]).
_STERN_NATIVE_OPTIONS: tuple[NativeOptionField, ...] = (
    NativeOptionField(
        "seed",
        "std::uint64_t",
        DEFAULT_SEED,
        ("--seed",),
        0,
        _PYTHON_RESOLVED,
        DEFAULT_SEED,
        "seed",
        "Base seed for the permutation schedule.",
    ),
    NativeOptionField(
        "seed_count",
        "int",
        0,
        ("--seed-count",),
        0,
        _PYTHON_RESOLVED,
        _POLICY_DERIVED,
        "stern_seed_count",
        (
            'Independent streams set by `engine_options={"stern_seed_count": N}`. Zero uses a shared '
            'counter seeded by `(seed, index)`. With `geUpdate="cc1"`, zero uses 16 walks sharing the '
            "budget."
        ),
    ),
    NativeOptionField(
        "iter_count",
        "int",
        2147483647,
        ("--iter-count",),
        1,
        _PYTHON_RESOLVED,
        _POLICY_DERIVED,
        "iterCount",
        "With `seed_count=0` the count is the shared total; `trials` sets a budget.",
    ),
    NativeOptionField(
        "threads",
        "int",
        0,
        ("--threads",),
        -1,
        _PYTHON_RESOLVED,
        0,
        "threads",
        "Worker threads; zero uses the available CPUs and -1 uses all hardware threads.",
    ),
    NativeOptionField(
        "max_vectors",
        "int",
        0,
        ("--max-vectors",),
        0,
        _PYTHON_RESOLVED,
        0,
        "max_vectors",
        "Soft retained-row budget. Zero leaves the row-count cap unbounded.",
    ),
    NativeOptionField(
        "memory_budget_mb",
        "int",
        0,
        ("--memory-budget-mb",),
        0,
        _PYTHON_RESOLVED,
        0,
        "memory_budget_mb",
        "Admission and planning budget for the modeled native allocations (an OS limit bounds "
        "process RSS); zero selects the shared RAM/cgroup-derived default budget.",
    ),
    NativeOptionField(
        "unsafe_unbounded_memory",
        "bool",
        False,
        ("--unsafe-unbounded-memory",),
        None,
        _PYTHON_RESOLVED,
        False,
        "",
        (
            "Python enables this for a Stern fallback after enumeration when memory_budget_mb is zero. "
            "Positive memory budgets still apply."
        ),
    ),
    NativeOptionField(
        "result_transport",
        "int",
        0,
        (),
        None,
        _INTERNAL_OPTION,
        None,
        "",
        "Transport selector the adapter sets: 0 stores, 1 returns packed rows.",
    ),
    NativeOptionField(
        "memory_guard_rows",
        "std::size_t",
        0,
        ("--memory-guard-rows",),
        0,
        _PYTHON_RESOLVED,
        0,
        "memoryGuardRows",
        "Zero sets the guard an eighth below row capacity. An explicit guard gets an eighth of reserve capacity.",
    ),
    NativeOptionField(
        "low_weight_class_count",
        "int",
        1,
        ("--low-weight-class-count",),
        0,
        _PYTHON_RESOLVED,
        0,
        "low_weight_class_count",
        "A direct native call retains the single lowest weight class; the Python default retains the "
        'rank-supporting frontier reported as `objective="rank-frontier"`.',
    ),
    NativeOptionField(
        "tb",
        "int",
        1,
        ("--tb",),
        1,
        _PYTHON_RESOLVED,
        1,
        "tb",
        "Block count for symplectic layouts and block-support scoring.",
    ),
    NativeOptionField("p1", "int", 1, ("--p1",), 0, _PYTHON_RESOLVED, 1, "p1", ""),
    NativeOptionField("p2", "int", 1, ("--p2",), 0, _PYTHON_RESOLVED, 1, "p2", ""),
    NativeOptionField(
        "window",
        "int",
        12,
        ("--window",),
        0,
        _PYTHON_RESOLVED,
        12,
        "window",
        "",
    ),
    NativeOptionField(
        "windows_per_eval", "int", 1, ("--windows-per-eval",), 1, _PYTHON_RESOLVED, 1, "windowsPerEval", ""
    ),
    NativeOptionField(
        "adaptive_window",
        "bool",
        False,
        ("--adaptive-window", "--no-adaptive-window"),
        None,
        _PYTHON_RESOLVED,
        _POLICY_DERIVED,
        "adaptiveWindow",
        "Python enables adaptiveWindow when neither window nor adaptiveWindow is set (and independent free columns "
        "exist); fixing window leaves it False.",
    ),
    NativeOptionField(
        "window_target_matches",
        "int",
        256,
        ("--window-target-matches",),
        1,
        _PYTHON_RESOLVED,
        256,
        "windowTargetMatches",
        "",
    ),
    NativeOptionField(
        "pq_feasibility_bound",
        "double",
        0.0,
        ("--pq-feasibility-bound",),
        0.0,
        _PYTHON_RESOLVED,
        0.0,
        "pqFeasibilityBound",
        "",
    ),
    NativeOptionField(
        "unsafe_unbounded_work",
        "bool",
        False,
        ("--unsafe-unbounded-work",),
        None,
        _PYTHON_RESOLVED,
        False,
        "",
        "Python enables this for a Stern fallback after enumeration. The search cutoff bounds its work.",
    ),
    NativeOptionField(
        "prune_by_best",
        "bool",
        True,
        ("--prune-by-best", "--no-prune-by-best"),
        None,
        _PYTHON_RESOLVED,
        False,
        "pruneByBest",
        "Python turns it on only for low_weight_class_count=1, so the rank-frontier default keeps "
        "candidates heavier than the best class.",
    ),
    NativeOptionField("weight_floor", "int", 0, ("--weight-floor",), 0, _PYTHON_RESOLVED, 0, "weightFloor", ""),
    NativeOptionField("weight_ceiling", "int", 0, ("--weight-ceiling",), 0, _PYTHON_RESOLVED, 0, "weightCeiling", ""),
    NativeOptionField(
        "stab_trials",
        "int",
        0,
        ("--stab-trials",),
        0,
        _PYTHON_RESOLVED,
        DEFAULT_LOW_WEIGHT_STAB_TRIALS,
        "stabTrials",
        "Python resolves the shared stability window; a direct native call leaves stability stopping off.",
    ),
    NativeOptionField(
        "stab_target",
        "int",
        0,
        ("--stab-target",),
        0,
        _PYTHON_RESOLVED,
        DEFAULT_LOW_WEIGHT_STAB_TARGET,
        "stabTarget",
        "Stability stopping is opt-in on both transports.",
    ),
    NativeOptionField(
        "unique_target",
        "int",
        0,
        ("--unique-target",),
        0,
        _PYTHON_RESOLVED,
        0,
        "uniqueTarget",
        "Needs threads=1 and one merged store: several CC walks or seed streams are refused.",
    ),
    NativeOptionField(
        "saturation_target",
        "double",
        0.0,
        ("--saturation-target",),
        0.0,
        _PYTHON_RESOLVED,
        _POLICY_DERIVED,
        "saturationTarget",
        "Python sends 0.005 when no trial budget is given (the default stop, capped by the time cutoff), "
        "else 0.0 unless set. Several CC walks or seed streams keep their own stores and merge them into one at "
        "every round (sized from stabTrials with a floor of 1-2 walk windows on CC walks or 64 evaluations on "
        "non-CC streams, growing to an eighth of a stream's evaluations; a walk's round ends where it "
        "re-initializes), where the stop decides; the rigorous sampler's walks and a stab_target stop refuse it.",
    ),
    NativeOptionField(
        "saturation_min_hits",
        "int",
        SATURATION_MIN_HITS_DEFAULT,
        ("--saturation-min-hits",),
        SATURATION_MIN_HITS_MIN,
        _PYTHON_RESOLVED,
        SATURATION_MIN_HITS_DEFAULT,
        "saturationMinHits",
        f"At most {SATURATION_MIN_HITS_MAX}.",
    ),
    NativeOptionField(
        "windowed_hits",
        "bool",
        True,
        ("--windowed-hits",),
        0,
        _PYTHON_RESOLVED,
        True,
        "windowedHits",
        "The command line takes 0 or 1.",
    ),
    NativeOptionField(
        "unique_target_weight",
        "int",
        0,
        ("--unique-target-weight",),
        0,
        _PYTHON_RESOLVED,
        0,
        "uniqueTargetWeight",
        "",
    ),
    NativeOptionField(
        "cc_confirmation_batches",
        "int",
        0,
        ("--cc-confirmation-batches",),
        0,
        _PYTHON_RESOLVED,
        0,
        "ccConfirmationBatches",
        "",
    ),
    NativeOptionField(
        "cc_restart_interval", "int", 0, ("--cc-restart-interval",), 0, _PYTHON_RESOLVED, 0, "ccRestartInterval", ""
    ),
    NativeOptionField(
        "cc_walk",
        "bool",
        False,
        ("--cc-walk",),
        None,
        _PYTHON_RESOLVED,
        False,
        "geUpdate",
        'Selected by the `geUpdate="cc1"` method parameter; the default `"uniform"` leaves it off.',
    ),
    NativeOptionField(
        "rigorous_sampler",
        "int",
        0,
        (),
        0,
        _NATIVE_DEFAULT,
        0,
        "rigorousSampler",
        "0 off, 1 `ge`, 2 `stern`; sent only when `rigorousSampler` is set.",
    ),
    NativeOptionField(
        "rigorous_subset",
        "int",
        0,
        (),
        0,
        _NATIVE_DEFAULT,
        0,
        "rigorousSubset",
        "Sent with the rigorous sampler; zero is ceil(rank / pivots per coordinate).",
    ),
    NativeOptionField(
        "rigorous_window",
        "int",
        -1,
        (),
        -1,
        _NATIVE_DEFAULT,
        -1,
        "rigorousWindow",
        "Sent with the rigorous sampler; -1 sizes the window automatically.",
    ),
    NativeOptionField(
        "rigorous_deficiency_cap",
        "int",
        0,
        (),
        0,
        _NATIVE_DEFAULT,
        0,
        "rigorousDeficiencyCap",
        "Sent with the rigorous sampler; zero is no cap.",
    ),
    NativeOptionField(
        "bound_target",
        "double",
        0.0,
        (),
        0,
        _NATIVE_DEFAULT,
        0.0,
        "boundTarget",
        "Sent with the rigorous sampler (Python default 0.01).",
    ),
    NativeOptionField(
        "bound_stop",
        "bool",
        False,
        (),
        None,
        _NATIVE_DEFAULT,
        False,
        "boundStop",
        "Sent with the rigorous sampler.",
    ),
    NativeOptionField(
        "bound_data_slack",
        "double",
        0.0,
        (),
        0,
        _NATIVE_DEFAULT,
        0.0,
        "boundDataSlack",
        "Sent with the rigorous sampler (Python default boundTarget / 4, or 0.0025 when boundTarget is 0).",
    ),
    NativeOptionField(
        "stable_cw",
        "bool",
        False,
        ("--stable-cw", "--no-stable-cw"),
        None,
        _PYTHON_RESOLVED,
        False,
        "stableCw",
        "Python sets it from `stab_target`.",
    ),
    NativeOptionField(
        "rank_aware_exit",
        "bool",
        False,
        ("--rank-aware-exit", "--no-rank-aware-exit"),
        None,
        _PYTHON_RESOLVED,
        False,
        "rankAwareExit",
        "Python permits it for the rank-frontier objective only while a requested stability window is active.",
    ),
    NativeOptionField(
        "input_rank",
        "int",
        0,
        ("--input-rank",),
        0,
        _PYTHON_RESOLVED,
        _SHAPE_DERIVED,
        "inputRank",
        "Python forwards the rowspace rank it already computed; a direct native call asserts none.",
    ),
    NativeOptionField(
        "low_weight_timeout_sec",
        "double",
        low_weight_timeout(None),
        ("--low-weight-timeout-sec",),
        0.0,
        _PYTHON_RESOLVED,
        low_weight_timeout(None),
        "lowWeightTimeoutSec",
        (
            "The cutoff bounds native search. Python finalization uses the call deadline. A cutoff "
            'records `low_weight_timeout_status="search-cutoff"`.'
        ),
        "autkit_generated::kLowWeightTimeoutSec",
    ),
    NativeOptionField(
        "include_basis_rows",
        "bool",
        True,
        ("--include-basis-rows", "--no-include-basis-rows"),
        None,
        _PYTHON_RESOLVED,
        True,
        "includeBasisRows",
        "",
    ),
    NativeOptionField(
        "progress",
        "bool",
        False,
        ("--progress",),
        None,
        _PYTHON_RESOLVED,
        False,
        "",
        "Throttled stderr progress bar; Python entry points leave it off.",
    ),
    NativeOptionField(
        "environment_controls_prepared",
        "bool",
        False,
        (),
        None,
        _INTERNAL_OPTION,
        None,
        "",
        "Witness that process-environment controls were snapshotted while Python still held the GIL.",
    ),
    NativeOptionField(
        "resolved_timeline_enabled",
        "bool",
        False,
        (),
        None,
        _INTERNAL_OPTION,
        None,
        "",
        "Snapshotted timeline control.",
    ),
    NativeOptionField(
        "resolved_default_memory_budget_bytes",
        "std::uint64_t",
        0,
        (),
        None,
        _INTERNAL_OPTION,
        None,
        "",
        "Snapshotted shared default memory budget (AUTKIT_MEMORY_BUDGET_MB is read once).",
    ),
)

_RANDOM_GE_NATIVE_OPTIONS: tuple[NativeOptionField, ...] = (
    NativeOptionField(
        "seed",
        "std::uint64_t",
        DEFAULT_SEED,
        ("--seed",),
        0,
        _PYTHON_RESOLVED,
        DEFAULT_SEED,
        "seed",
        "Base seed for the random basis schedule.",
    ),
    NativeOptionField(
        "trials",
        "int",
        0,
        ("--trials",),
        0,
        _PYTHON_RESOLVED,
        0,
        "trials",
        "Outer evaluation budget for the random-GE search; zero is unbounded, so the search's own stop (saturation "
        "unless replaced) or a time cutoff ends it.",
    ),
    NativeOptionField(
        "stab_trials",
        "int",
        DEFAULT_LOW_WEIGHT_STAB_TRIALS,
        ("--stab-trials",),
        0,
        _PYTHON_RESOLVED,
        DEFAULT_LOW_WEIGHT_STAB_TRIALS,
        "stab_trials",
        "Evaluations in one stability batch; on random-GE the batch is also the unit of parallel "
        "dispatch, so this value caps worker concurrency.",
    ),
    NativeOptionField(
        "stab_target",
        "int",
        DEFAULT_LOW_WEIGHT_STAB_TARGET,
        ("--stab-target",),
        0,
        _PYTHON_RESOLVED,
        DEFAULT_LOW_WEIGHT_STAB_TARGET,
        "stab_target",
        "Consecutive stable batches required before the search stops; zero (the default) disables stability stopping.",
    ),
    NativeOptionField(
        "unique_target",
        "int",
        0,
        ("--unique-target",),
        0,
        _NATIVE_DEFAULT,
        0,
        "uniqueTarget",
        "Needs the fixed-duration worker-local lane with one worker.",
    ),
    NativeOptionField(
        "saturation_target",
        "double",
        0.0,
        ("--saturation-target",),
        0.0,
        _PYTHON_RESOLVED,
        _POLICY_DERIVED,
        "saturationTarget",
        "Python sends 0.005 when no trial budget is given and fixed_duration is off (the default stop, capped by the "
        "time cutoff), else 0.0 unless set. The fixed-duration worker-local lane accepts it with one worker only: "
        "each worker keeps its own store.",
    ),
    NativeOptionField(
        "saturation_min_hits",
        "int",
        SATURATION_MIN_HITS_DEFAULT,
        ("--saturation-min-hits",),
        SATURATION_MIN_HITS_MIN,
        _PYTHON_RESOLVED,
        SATURATION_MIN_HITS_DEFAULT,
        "saturationMinHits",
        f"At most {SATURATION_MIN_HITS_MAX}.",
    ),
    NativeOptionField(
        "windowed_hits",
        "bool",
        True,
        ("--windowed-hits",),
        0,
        _PYTHON_RESOLVED,
        True,
        "windowedHits",
        "The command line takes 0 or 1.",
    ),
    NativeOptionField(
        "unique_target_weight",
        "int",
        0,
        ("--unique-target-weight",),
        0,
        _NATIVE_DEFAULT,
        0,
        "uniqueTargetWeight",
        "",
    ),
    NativeOptionField(
        "low_weight_timeout_sec",
        "double",
        low_weight_timeout(None),
        ("--low-weight-timeout-sec",),
        0.0,
        _PYTHON_RESOLVED,
        low_weight_timeout(None),
        "low_weight_timeout_sec",
        (
            "Native search cutoff in seconds. Zero is unbounded. Python caps it at half of the time left "
            "under a call deadline. Finalization follows within that deadline."
        ),
        "autkit_generated::kLowWeightTimeoutSec",
    ),
    NativeOptionField(
        "max_exhaustive_rows",
        "int",
        EXHAUSTIVE_MAX_RANK,
        ("--max-exhaustive-rows",),
        0,
        _PYTHON_RESOLVED,
        _POLICY_DERIVED,
        "max_exhaustive_rows",
        "Independent-rank threshold below which rowspace enumeration answers the call exactly. "
        f"The Python value follows the resolved completion policy: `{EXHAUSTIVE_MAX_RANK}` "
        "under `completion_mode='auto-small'` (the default) and `0` under `'off'`. A direct "
        f"native call always starts from the native `{EXHAUSTIVE_MAX_RANK}`.",
        "autkit_generated::kMaxExhaustiveRows",
    ),
    NativeOptionField(
        "max_vectors",
        "int",
        0,
        ("--max-vectors",),
        0,
        _PYTHON_RESOLVED,
        0,
        "max_vectors",
        "Soft retained-row budget; zero disables it.",
    ),
    NativeOptionField(
        "low_weight_class_count",
        "int",
        0,
        ("--low-weight-class-count",),
        0,
        _PYTHON_RESOLVED,
        0,
        "low_weight_class_count",
        "Retain the N lowest positive weight classes; zero keeps the stable rank-support frontier.",
    ),
    NativeOptionField(
        "threads",
        "int",
        0,
        ("--threads",),
        -1,
        _PYTHON_RESOLVED,
        0,
        "threads",
        "Worker threads; zero uses the available CPUs and -1 uses all hardware threads.",
    ),
    NativeOptionField(
        "worker_thread_budget",
        "int",
        0,
        ("--worker-thread-budget",),
        0,
        _NATIVE_DEFAULT,
        None,
        "worker_thread_budget",
        "Outer-scheduler ceiling used when threads is zero. Forwarded only when the caller names a budget.",
    ),
    NativeOptionField(
        "tb",
        "int",
        1,
        ("--tb",),
        1,
        _PYTHON_RESOLVED,
        1,
        "tb",
        "Block count for symplectic layouts and block-support scoring.",
    ),
    NativeOptionField(
        "memory_budget_requested_mb",
        "int",
        0,
        ("--memory-budget-mb",),
        0,
        _NATIVE_DEFAULT,
        None,
        "memory_budget_mb",
        "Requested admission and planning budget for the modeled native allocations (an OS "
        "limit bounds process RSS). Forwarded only for a positive request; zero selects "
        "the shared RAM/cgroup-derived default budget.",
    ),
    NativeOptionField(
        "memory_guard_rows",
        "long long",
        0,
        ("--memory-guard-rows",),
        0,
        _NATIVE_DEFAULT,
        None,
        "memory_guard_rows",
        "Extra row guard below the budget-derived capacity; heaviest whole classes are evicted at "
        "it. Forwarded only when the caller names a guard.",
    ),
    NativeOptionField(
        "bitslice_min_cols",
        "int",
        192,
        ("--bitslice-min-cols",),
        0,
        _PYTHON_RESOLVED,
        192,
        "bitslice_min_cols",
        "Minimum column count before the bitsliced packed elimination path is used.",
    ),
    NativeOptionField(
        "adaptive_weight_trials",
        "bool",
        True,
        ("--adaptive-weight-trials", "--no-adaptive-weight-trials"),
        None,
        _PYTHON_RESOLVED,
        True,
        "adaptive_weight_trials",
        "Adapt trial batches by observed weight growth.",
    ),
    NativeOptionField(
        "fixed_duration",
        "bool",
        False,
        ("--fixed-duration",),
        None,
        _NATIVE_DEFAULT,
        None,
        "fixed_duration",
        (
            "Ignore the stability and exhausted-class stops: run until the trial budget, the time cutoff or a "
            'capacity stop. Forwarded only when the caller sets `engine_options={"fixed_duration": True}`.'
        ),
    ),
    NativeOptionField(
        "ge_merge",
        "std::string",
        "",
        ("--ge-merge",),
        None,
        _NATIVE_DEFAULT,
        None,
        "ge_merge",
        (
            'Random-GE merge lane: `"batch"`, or `"end"` (worker-local stores merged once at the stop; requires '
            '`--fixed-duration`); empty selects `"end"` under `--fixed-duration` and `"batch"` otherwise. Python '
            'sends `"batch"` for an explicit saturationTarget under fixed_duration on several workers when ge_merge is '
            'unset (reported as `ge_merge_reason`); an explicit `"end"` there is refused.'
        ),
    ),
    NativeOptionField(
        "use_bitslice64",
        "bool",
        True,
        ("--bitslice64", "--no-bitslice64"),
        None,
        _NATIVE_DEFAULT,
        None,
        "bitslice64",
        "Bitsliced packed elimination path for at most 64 rows. Forwarded only when the caller names a side.",
    ),
    NativeOptionField(
        "exhaustive_lazy_unpack",
        "bool",
        False,
        ("--exhaustive-lazy-unpack", "--no-exhaustive-lazy-unpack"),
        None,
        _NATIVE_DEFAULT,
        None,
        "exhaustive_lazy_unpack",
        "Defer unpacking exhaustive packed rows until they are read. Forwarded only when the caller names a side.",
    ),
    NativeOptionField(
        "heuristic_merge_reserve",
        "bool",
        False,
        ("--heuristic-merge-reserve", "--no-heuristic-merge-reserve"),
        None,
        _NATIVE_DEFAULT,
        None,
        "heuristic_merge_reserve",
        "Reserve destination buckets before the heuristic merge. Forwarded only when the caller names a side.",
    ),
    NativeOptionField(
        "include_basis_rows",
        "bool",
        True,
        ("--include-basis-rows", "--no-include-basis-rows"),
        None,
        _NATIVE_DEFAULT,
        None,
        "",
        (
            "Seed the supplied generator rows into the retained store before the batch loop; the Python "
            "route keeps the native default."
        ),
    ),
    NativeOptionField(
        "rank_aware_exit",
        "bool",
        False,
        ("--rank-aware-exit", "--no-rank-aware-exit"),
        None,
        _NATIVE_DEFAULT,
        None,
        "rankAwareExit",
        "Forwarded when the caller sets `rankAwareExit=True` in `low_weight_params`.",
    ),
    NativeOptionField(
        "pair_scan_override",
        "int",
        -2,
        ("--pair-scan",),
        None,
        _NATIVE_DEFAULT,
        None,
        "pairScan",
        "The command line takes 0 (off), 1 (force where structurally applicable), or auto (gate decides); "
        "omitted defers to AUTKIT_RANDOM_GE_PAIR_SCAN and then the gate.",
    ),
)


def native_option_metadata(method: object) -> tuple[NativeOptionField, ...]:
    """Return the native option table owned for one low-weight method.

    Args:
        method: Public low-weight method selector, as accepted by
            `method_parameter_metadata`.

    Returns:
        One row per native option, in declaration order, covering the C++
        member, its CLI flag spellings, the native and Python defaults, and
        the lowest accepted value.

    Raises:
        ValueError: The method has no native option table.
    """
    normalized = _normalized_method(method)
    if normalized in STERN_LW_MODES:
        return _STERN_NATIVE_OPTIONS
    if normalized in _RANDOM_GE_LW_MODES:
        return _RANDOM_GE_NATIVE_OPTIONS
    raise ValueError(f"no native option metadata exists for low-weight method {method!r}")
