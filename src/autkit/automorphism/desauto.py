"""Desauto backend: native argument building, backend policy and failure handling.

Builds the `automorphisms` helper argv, resolves the requested exact backend,
sizes Desauto for QPCM-shaped inputs, and classifies Desauto failures into
retry, timeout and abort outcomes.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..low_weight._low_weight_common import (
    DEFAULT_SATURATION_MIN_HITS,
    DEFAULT_WINDOWED_HITS,
    canonical_ge_update,
    resolve_saturation_target,
)
from ..runtime._thread_budget import _resolve_worker_threads
from ..runtime.deadline import low_weight_share
from .completion import _safe_payload_value, _safe_text_field
from .native_runtime import _validate_worker_thread_budget


def _desauto_source_for_direct_vectors(*, store_in: str | Path | None) -> str:
    return "codeword-input" if store_in is not None else "supplied"


_DESAUTO_VECTOR_RETRY_RETURN_CODES = {134, 138, 139}


_DESAUTO_TIMEOUT_RETURN_CODE = 124


def _desauto_timeout_result(failure: object) -> dict[str, object] | None:
    """Turn a Desauto timeout failure into a `status="timeout"` payload.

    A timed-out backend produced no group, so the payload carries no order and
    no generators; callers report it as a timeout.
    """
    if not isinstance(failure, dict) or _safe_text_field(failure, "status") == "ok":
        return None
    codes = {_safe_payload_value(failure, key, -1) for key in ("return_code", "binding_rc")}
    if _DESAUTO_TIMEOUT_RETURN_CODE not in codes:
        return None
    out = dict(failure)
    out.update(
        {
            "status": "timeout",
            "order": None,
            "generators": [],
            "generator_count": 0,
            "complete_code_automorphism_result": False,
        }
    )
    return out


_DESAUTO_FAILURE_TEXT_FIELDS = ("message", "error", "log", "stderr", "stdout")


_DESAUTO_FAILURE_TEXT_FIELD_LIMIT = 4096


def _safe_failure_message(payload: object) -> str:
    """Join a bounded prefix of exact built-in diagnostic fields."""
    parts: list[str] = []
    for key in _DESAUTO_FAILURE_TEXT_FIELDS:
        value = _safe_payload_value(payload, key)
        if type(value) is str:
            parts.append(value[:_DESAUTO_FAILURE_TEXT_FIELD_LIMIT])
    return " ".join(parts)


def _desauto_abort_retry_trigger(failure: object) -> str:
    """Return a short retry trigger for Leon desauto abort-like failures.

    The native binding can expose the parsed payload directly, while the CLI
    route wraps stdout/stderr in a `RuntimeError`. The detector is narrow, so
    ordinary `desauto` correctness errors and timeouts stay visible to
    callers.
    """
    if isinstance(failure, dict):
        if _safe_text_field(failure, "status") == "ok":
            return ""
        for key in ("return_code", "binding_rc"):
            raw_code = _safe_payload_value(failure, key, -1)
            if type(raw_code) is not int:
                continue
            code = raw_code
            if code in _DESAUTO_VECTOR_RETRY_RETURN_CODES:
                return f"return_code={code}"
        return _desauto_abort_retry_trigger(_safe_failure_message(failure))

    compact = str(failure).lower().replace(" ", "")
    if "desauto" not in compact:
        return ""
    for code in sorted(_DESAUTO_VECTOR_RETRY_RETURN_CODES):
        markers = (
            f'"return_code":{code}',
            f"'return_code':{code}",
            f"return_code={code}",
            f"rc={code}",
        )
        if any(marker in compact for marker in markers):
            return f"return_code={code}"
    if any(marker in compact for marker in ("sigabrt", "sigsegv", "segfault")):
        return "signal-abort"
    if any(marker in compact for marker in ("doublefree", "corruption", "invalidsize")):
        return "heap-abort"
    return ""


# Leon's compiled `-mb` default in the `large` build (`LEON_COMPILED_BASE_SIZE`
# in `desauto_limits.hpp`) and the floor for explicit base-size requests.
# A base has at most as many points as Leon's permutation degree, where retries stop.
_DESAUTO_MIN_SAFE_EXPLICIT_BASE_SIZE = 128

# After an overflow the next rung is four times the cap that was hit.
_DESAUTO_BASE_SIZE_GROWTH = 4


_DESAUTO_BASE_SIZE_EXHAUSTED_MARKERS = (
    # constructRBase guard (third_party/leon/src/cstrbas.c).
    "r-basesizeexceededmaxbasesize",
    # insertBasePoint guard (third_party/leon/src/chbase.c).
    "basesizeexceededmaximumof",
)


def _desauto_base_size_exhausted_trigger(failure: object) -> str:
    """Return a retry trigger when Leon desauto stopped at its `-mb` cap.

    Leon's base-level arrays hold only `maxBaseSize+2` entries; the bounds
    guards in `constructRBase`/`insertBasePoint` reject runs whose base would
    outgrow `-mb` with a clean rc=15, leaving the heap intact. That
    failure is always recoverable by rerunning with a larger `-mb` (the
    arrays are tiny), so `find_automorphisms` retries up a bounded ladder.
    """
    if isinstance(failure, Mapping):
        if _safe_text_field(failure, "status") == "ok":
            return ""
        return _desauto_base_size_exhausted_trigger(_safe_failure_message(failure))
    compact = str(failure).lower().replace(" ", "")
    for marker in _DESAUTO_BASE_SIZE_EXHAUSTED_MARKERS:
        if marker in compact:
            return "desauto-base-size-exhausted"
    return ""


def _desauto_base_size_retry_value(failure: object, current_base_size: int, degree: int) -> int:
    """Return the next `-mb` rung after a base-size failure (0 = stop).

    The failed run reports the cap it hit (the explicit `desauto_base_size`,
    or the binary's compiled default when `-mb` was not passed). The next rung
    is `_DESAUTO_BASE_SIZE_GROWTH` times the larger of that report, the request
    and `_DESAUTO_MIN_SAFE_EXPLICIT_BASE_SIZE`, capped at Leon's permutation
    `degree`; a run that already had the degree stops. Leon's memory is not
    bounded by the native memory budget, which excludes solver children.
    """
    reported = 0
    failure_text = _safe_failure_message(failure) if isinstance(failure, Mapping) else str(failure)
    match = re.search(r"(?:maxBaseSize of|maximum of)\s*(\d+)", failure_text)
    if match:
        reported = int(match.group(1))
    floor = max(int(max(0, current_base_size)), reported)
    if floor >= degree:
        return 0
    return int(min(_DESAUTO_BASE_SIZE_GROWTH * max(floor, _DESAUTO_MIN_SAFE_EXPLICIT_BASE_SIZE), degree))


def _desauto_helper_failure(failure: BaseException) -> bool:
    """Whether an automorphisms-helper error is a Desauto failure or a memory refusal.

    Both are properties of the whole code that a smaller code can avoid; an
    invalid request or input is neither.
    """
    payload = getattr(failure, "payload", None)
    if not isinstance(payload, Mapping):
        return False
    message = _safe_text_field(payload, "message")
    return message == "desauto failed" or "refused by memory preflight" in message


def _desauto_failure_summary(failure: object, *, limit: int = 240) -> str:
    """Return a compact summary for a backend failure payload or exception."""
    if isinstance(failure, dict):
        message = str(failure.get("message", "") or "").strip()
        code = failure.get("return_code", failure.get("binding_rc", ""))
        parts = []
        if code != "":
            parts.append(f"return_code={code}")
        if message:
            parts.append(message)
        summary = "; ".join(parts) if parts else str(failure)
    else:
        summary = str(failure)
    summary = summary.replace("\n", " ").strip()
    if len(summary) > int(limit):
        summary = summary[: int(limit) - 3] + "..."
    return summary


# Kernel switches forwarded as `--<flag>` when True and `--no-<flag>` when False.
_TRISTATE_TUNING_FLAGS = (
    ("bitslice64", "bitslice64"),
    ("adaptive_weight_trials", "adaptive-weight-trials"),
    ("exhaustive_lazy_unpack", "exhaustive-lazy-unpack"),
    ("heuristic_merge_reserve", "heuristic-merge-reserve"),
)


def _build_automorphisms_argv(
    *,
    backend_effective: str,
    desauto_cmd: str,
    desauto_bundled: bool = False,
    desauto_unchecked: bool = False,
    desauto_base_size: int,
    timeout_sec: float,
    tmp_dir: str,
    seed: int,
    max_exhaustive_rows: int,
    max_vectors: int,
    low_weight_class_count: int,
    trials: int,
    stab_trials: int,
    stab_target: int,
    low_weight_timeout_sec: float,
    threads: int,
    worker_thread_budget: int | None = None,
    tb: int,
    low_weight_method: str,
    max_generators: int,
    add_b: bool,
    add_b_to_checks: bool,
    memory_budget_mb: int,
    memory_budget_defaulted: bool = False,
    random_ge_params: Mapping[str, Any] | None = None,
    trial_budget: bool = False,
    show_progress: bool | None = None,
    profile: bool,
    dump_vectors_path: str | None,
    known_subgroup_cols_path: str | None = None,
    tuning: Mapping[str, Any],
) -> list[str]:
    # Name Desauto in native arguments only when the exact backend runs.
    # Configuration validates explicit helper paths.
    # `desauto_bundled` says the command is the bundled Leon build, which the
    # native in-process solver may replace; a caller's own command always runs.
    # `desauto_unchecked` says it is not yet smoke-checked: where the in-process
    # solver declines, the engine hands the run back instead of launching it.
    desauto_argv = (
        [
            "--desauto",
            str(desauto_cmd),
            *(["--desauto-bundled"] if desauto_bundled else []),
            *(["--desauto-unchecked"] if desauto_unchecked else []),
        ]
        if str(backend_effective) == "desauto"
        else []
    )
    argv = [
        "--backend",
        str(backend_effective),
        *desauto_argv,
        "--desauto-base-size",
        str(max(0, int(desauto_base_size))),
        "--desauto-timeout-sec",
        str(max(0.0, float(timeout_sec))),
        "--tmp-dir",
        str(tmp_dir),
        "--seed",
        str(int(seed)),
        "--max-exhaustive-rows",
        str(int(max_exhaustive_rows)),
        "--max-vectors",
        str(max(0, int(max_vectors))),
        "--low-weight-class-count",
        str(max(0, int(low_weight_class_count))),
        "--trials",
        str(int(trials)),
        "--stab-trials",
        str(int(stab_trials)),
        "--stab-target",
        str(int(stab_target)),
        "--threads",
        str(int(threads)),
        "--tb",
        str(int(tb)),
        "--lw-mode",
        str(low_weight_method),
        "--max-json-generators",
        str(int(max_generators)),
    ]
    worker_thread_budget = _validate_worker_thread_budget(threads, worker_thread_budget)
    if worker_thread_budget is not None:
        argv.extend(["--worker-thread-budget", str(worker_thread_budget)])
    # `low_weight_timeout_sec` bounds the native search; under a call deadline
    # it takes at most half the time left. Always forwarded: an omitted flag
    # would select the native default cutoff, while an explicit 0 stays
    # unbounded when no deadline is set.
    argv.extend(["--low-weight-timeout-sec", str(low_weight_share(float(low_weight_timeout_sec)))])
    if show_progress:
        argv.append("--progress")
    if tuning.get("desauto_mode", "code") == "matrix":
        argv.extend(["--desauto-mode", "matrix"])
    if int(tuning["desauto_strong_gens"]) > 0:
        argv.extend(["--desauto-strong-gens", str(int(tuning["desauto_strong_gens"]))])
    if int(tuning["desauto_reduce_threshold"]) > 0:
        argv.extend(["--desauto-reduce-threshold", str(int(tuning["desauto_reduce_threshold"]))])
    if int(tuning["desauto_max_word_length"]) > 0:
        argv.extend(["--desauto-max-word-length", str(int(tuning["desauto_max_word_length"]))])
    if known_subgroup_cols_path:
        argv.extend(["--known-subgroup-cols", str(known_subgroup_cols_path)])
    if add_b:
        argv.append("--add-b")
    if add_b_to_checks:
        argv.append("--add-b-to-checks")
    if int(memory_budget_mb) < 0:
        raise ValueError("memory_budget_mb must be non-negative")
    if int(memory_budget_mb) > 0:
        argv.extend(["--memory-budget-mb", str(int(memory_budget_mb))])
        if memory_budget_defaulted:
            argv.append("--memory-budget-defaulted")
    if tuning["memory_guard_rows"] is not None:
        argv.extend(["--memory-guard-rows", str(max(0, int(tuning["memory_guard_rows"])))])
    if tuning["perm_schedule_path"]:
        argv.extend(["--perm-schedule", str(tuning["perm_schedule_path"])])
    params = random_ge_params or {}
    if canonical_ge_update(params.get("geUpdate", "uniform")) == "cc1":
        argv.append("--cc-walk")
    if bool(params.get("rankAwareExit", False)):
        argv.append("--rank-aware-exit")
    unique_target = int(params.get("uniqueTarget", 0))
    if unique_target > 0:
        argv.extend(
            [
                "--unique-target",
                str(unique_target),
                "--unique-target-weight",
                str(int(params.get("uniqueTargetWeight", 0))),
            ]
        )
    saturation_target = resolve_saturation_target(
        params,
        trial_budget=trial_budget,
        fixed_duration=bool(tuning["fixed_duration"]),
    )
    ge_merge = tuning["ge_merge"]
    if saturation_target > 0.0 and worker_local_saturation_needs_batch_merge(
        tuning,
        threads=threads,
        worker_thread_budget=worker_thread_budget,
        trials=trials,
        cc_walk="--cc-walk" in argv,
    ):
        ge_merge = "batch"
    if saturation_target > 0.0:
        argv.extend(["--saturation-target", repr(saturation_target)])
        argv.extend(["--saturation-min-hits", str(int(params.get("saturationMinHits", DEFAULT_SATURATION_MIN_HITS)))])
        argv.extend(["--windowed-hits", "1" if params.get("windowedHits", DEFAULT_WINDOWED_HITS) else "0"])
    if "pairScan" in params:
        pair_scan = params["pairScan"]
        argv.extend(["--pair-scan", "1" if pair_scan is True else ("0" if pair_scan is False else "auto")])
    for key, flag in _TRISTATE_TUNING_FLAGS:
        if tuning[key] is True:
            argv.append(f"--{flag}")
        elif tuning[key] is False:
            argv.append(f"--no-{flag}")
        if key == "bitslice64" and int(tuning["bitslice_min_cols"]) >= 0:
            argv.extend(["--bitslice-min-cols", str(int(tuning["bitslice_min_cols"]))])
    if tuning["adaptive"]:
        argv.append("--adaptive")
    if tuning["fixed_duration"]:
        argv.append("--fixed-duration")
    if ge_merge is not None:
        argv.extend(["--ge-merge", str(ge_merge)])
    if profile:
        argv.append("--profile")
    if dump_vectors_path:
        argv.extend(["--dump-vectors", str(dump_vectors_path)])
    return argv


GE_MERGE_AUTO_REASON = "saturation_target needs one merged store: fixed_duration on several workers merges per batch"
"""`ge_merge_reason` of a fixed-duration search whose unset ge_merge was resolved to "batch" for the saturation stop."""


def worker_local_saturation_needs_batch_merge(
    tuning: Mapping[str, Any], *, threads: int, worker_thread_budget: int | None, trials: int, cc_walk: bool
) -> bool:
    """Whether a saturation stop on fixed-duration random-GE takes the batch merge; raises where it cannot.

    The worker-local lane (fixed_duration with ge_merge="end", its default) keeps one store per worker and merges
    them only at the stop, so no decision could see the merged rows. With several workers an unset ge_merge therefore
    resolves to "batch", one store merged after every batch (reported as `ge_merge_reason`), and an explicit "end" is
    refused before the native call. The worker count is the requested one, as for Stern's stores: the resolved
    threads, capped by worker_thread_budget, the CC walk count or the trial budget. The native memory plan may run
    fewer workers; the choice does not depend on it, so it does not change with the host's memory.
    """
    from ..low_weight.stern_ge_low_weight import _CC_WALK_COUNT

    if not tuning["fixed_duration"] or tuning["ge_merge"] == "batch" or tuning["perm_schedule_path"]:
        return False
    workers = _resolve_worker_threads(threads)
    if worker_thread_budget is not None:
        workers = min(workers, int(worker_thread_budget))
    if int(trials) > 0:
        workers = min(workers, int(trials))
    if cc_walk:
        workers = min(workers, _CC_WALK_COUNT)
    if workers <= 1:
        return False
    if tuning["ge_merge"] == "end":
        raise ValueError(
            "saturation_target on the fixed-duration worker-local lane needs one worker: its workers keep separate "
            "stores until the stop; use threads=1, or ge_merge='batch' (or leave it unset) for one merged store"
        )
    return True


def annotate_auto_ge_merge(payload: dict[str, Any], tuning: Mapping[str, Any]) -> None:
    """Record `ge_merge_reason` when an unset ge_merge under fixed_duration ran the batch merge (default "end")."""
    if tuning["fixed_duration"] and tuning["ge_merge"] is None and payload.get("ge_merge") == "batch":
        payload["ge_merge_reason"] = GE_MERGE_AUTO_REASON


def _resolve_backend_policy(backend: object) -> tuple[str, str]:
    """Check the requested backend (`desauto` or `none`) and return `(requested, effective)`."""
    requested = str(backend)
    if requested not in {"desauto", "none"}:
        raise ValueError(f"unknown backend {backend!r}; choose one of: desauto, none")
    return requested, requested


__all__: list[str] = []
