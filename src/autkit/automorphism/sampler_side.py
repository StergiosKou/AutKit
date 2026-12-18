"""Choose the side a classical sampler saturates: the code or its dual.

A binary code and its dual have the same coordinate automorphism group, so a
search may saturate the classes of either. What a saturation costs is set by
the rank frontier, the heaviest class the stop watches: a code built for a
large minimum distance has a large lightest class at a weight its dual, an
ordinary code, reaches with a few sparse classes much lighter. The
certification attempt picks its side by projected BZ work
(`select_bz_code`), which says nothing of the sampler's.

The rule reads the sampler itself. Both sides run the call's sampler, under
its stop, on the same elimination work (trials times rank squared), doubled
each round, the side the call was given first. A round's reading of a side
is the heaviest class its stop watches: `c` hits on `u` distinct rows give
the class size `N` of the occupancy model the stop is built on
(`N (1 - exp(-c / N)) = u`) and `x = c / N`
hits per row, and the stop needs about `x*` of them (`hits_to_stop`), so the
side is projected to stop after `work * x* / x`. A side that has not
spanned has no frontier and no reading, and one whose every hit was new has
no size yet. Once a side has `SIDE_MIN_HITS_PER_ROW` hits per row, the
smaller projection wins and the search runs there from its start. A side
that reached its stop inside a round has shown its whole search: the other
side runs no further than that work, and wins only by stopping on less.

What the rounds cost follows from the loop. Rounds that end at work `w`
with a side read at `x` hits per row cost under `4 w` in all (two sides,
doubling), against the `w x* / x` projected for that side, where `x*` is
at least `saturationMinHits`: under `4 x / x*` of it. When the side given
stops inside the first round, the rounds cost that search and at most the
same work on the other side.

The rule applies when the stop watches every class up to the rank frontier
(`low_weight_class_count=0`): those classes span the side searched, and
whole they give the same group from either side. The choice changes the
time a search takes and the rows it reports. Every generator is checked
against the code, so either side returns automorphisms of the code; an
uncertified search returns the whole group when the classes it saturated
are whole, on the side it searched.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import cast

SIDE_MIN_HITS_PER_ROW = 0.25
"""Hits per row, in a side's heaviest watched class, at which the sides are compared.

A class is then about a fifth found (`1 - exp(-1/4)`), so the rows of a side as near its stop span and its frontier
is the one it stops at; below it a side with sparse light classes still shows a frontier above its own."""

SIDE_FIRST_TRIALS = 1024
"""Trials of the first round on the side of smaller rank; each round doubles them."""

SIDE_PROBE_SHARE = 0.25
"""Share of the search cutoff the rounds may take; without a cutoff they run until the sides are compared."""

_EULER_GAMMA = 0.5772156649015329

_SAMPLER_SIDE: ContextVar[bool] = ContextVar("autkit_sampler_side", default=False)


@contextmanager
def sampler_side(enabled: bool) -> Iterator[None]:
    """Let the default sampler of this call run on the code or on its dual, whichever it projects cheaper."""
    token = _SAMPLER_SIDE.set(bool(enabled))
    try:
        yield
    finally:
        _SAMPLER_SIDE.reset(token)


def sampler_side_enabled() -> bool:
    """Whether the running call lets its sampler choose between the code and its dual."""
    return _SAMPLER_SIDE.get()


def occupancy_size(hits: int, distinct: int) -> float:
    """The class size `N` with `N (1 - exp(-hits / N)) = distinct`; infinite while every hit was new.

    The estimate the stop's coupon diagnostics use, solved by bisection.
    """
    if distinct <= 0 or hits <= distinct:
        return math.inf

    def excess(size: float) -> float:
        return size * -math.expm1(-hits / size) - distinct

    low = high = float(distinct)
    while excess(high) < 0.0:
        low, high = high, 2.0 * high
    for _ in range(200):
        middle = 0.5 * (low + high)
        if middle <= low or middle >= high:
            break
        if excess(middle) < 0.0:
            low = middle
        else:
            high = middle
    return high


def hits_to_stop(size: float, *, min_hits: int, target: float) -> float:
    """Hits per row at which a class of `size` rows stops: `max(x_M, ln((N + 1) / target))`.

    `x_M` solves `x = ln N + (M - 1) ln x - ln (M - 1)! + gamma`, the mean
    point at which every row has `M` hits;
    it is taken no lower than `M`, where that approximation ends.
    """
    floor = float(max(1, min_hits))
    rows = max(1.0, float(size))
    point = max(floor, math.log(rows) + _EULER_GAMMA)
    for _ in range(64):
        point = max(floor, math.log(rows) + (min_hits - 1) * math.log(point) - math.lgamma(min_hits) + _EULER_GAMMA)
    return max(point, math.log((rows + 1.0) / target)) if target > 0.0 else point


@dataclass(frozen=True)
class SideReading:
    """What one probe round says of a side."""

    trials: int
    stop: str | None  # the round's stop reason
    frontier_weight: int | None
    hits_per_row: float  # zero without a frontier, or while every hit was new
    projected_trials: float  # trials to the side's stop; infinite without a reading

    @property
    def stopped(self) -> bool:
        """The side reached its saturation stop inside the round."""
        return self.stop == "saturated"

    @property
    def cut(self) -> bool:
        """The round ended at the cutoff: its counts are not those of the round's trials."""
        return self.stop == "timeout"

    @property
    def ended(self) -> bool:
        """The search ended at a stop of its own that more trials do not move (a row cap, a memory guard)."""
        return self.stop not in ("trial-budget", "timeout", "saturated")

    def record(self) -> dict[str, object]:
        return {
            "trials": self.trials,
            "stop": self.stop,
            "frontier_weight": self.frontier_weight,
            "hits_per_row": self.hits_per_row,
            "projected_trials": None if not math.isfinite(self.projected_trials) else self.projected_trials,
        }


def read_side(payload: Mapping[str, object]) -> SideReading:
    """The reading of one probe round from its search payload.

    Evaluates every watched class in `saturation_classes` and reports the
    slowest-converging bottleneck class (largest projected trial count, lowest
    empirical hits per row) rather than only the heaviest weight class.
    """
    trials = int(cast(int, payload.get("low_weight_trials_done") or 0))
    reason = payload.get("low_weight_stop_reason")
    stop = None if reason is None else str(reason)
    classes = payload.get("saturation_classes")
    if not isinstance(classes, Mapping) or not classes or trials <= 0:
        return SideReading(trials, stop, None, 0.0, math.inf)
    min_hits = int(cast(int, payload.get("saturation_min_hits") or 1))
    target = float(cast(float, payload.get("saturation_target") or 0.0))
    if not math.isfinite(target) or target < 0.0:
        return SideReading(trials, stop, None, 0.0, math.inf)
    worst_weight: int | None = None
    worst_rate = math.inf
    worst_projected = -1.0
    for weight_key, raw_counts in classes.items():
        weight_i = int(weight_key)
        counts = cast("Mapping[str, int]", raw_counts)
        hits, distinct = int(counts["hits"]), int(counts["distinct"])
        size = occupancy_size(hits, distinct)
        if hits <= 0 or not math.isfinite(size) or size <= 0.0:
            rate, projected = 0.0, math.inf
        else:
            rate = hits / size
            needed = hits_to_stop(size, min_hits=min_hits, target=target)
            if not math.isfinite(rate) or rate <= 0.0 or not math.isfinite(needed):
                rate, projected = 0.0, math.inf
            else:
                projected = trials * max(1.0, needed / rate)
                if not math.isfinite(projected):
                    rate, projected = 0.0, math.inf
        if (
            worst_weight is None
            or projected > worst_projected
            or (projected == worst_projected and weight_i > worst_weight)
        ):
            worst_weight = weight_i
            worst_rate = rate
            worst_projected = projected
    if worst_weight is None:
        return SideReading(trials, stop, None, 0.0, math.inf)
    return SideReading(trials, stop, worst_weight, worst_rate, worst_projected)


def choose_side(
    probe: Callable[[str, int, float], Mapping[str, object]],
    ranks: Mapping[str, int],
    *,
    cutoff_sec: float,
) -> dict[str, object]:
    """Probe the two sides in doubling rounds and name the one the sampler runs on.

    `probe(side, trials, seconds)` runs the call's sampler on a side for at
    most `trials` trials and `seconds` (zero is unbounded) and returns its
    payload. `ranks` gives the two sides' ranks, the first key being the
    side the call would search without the rule: it is probed first, keeps
    ties, and keeps the search when nothing was read. Once a side stops
    inside a round the other is probed for no more than the same work, the
    most on which it could still win. Under a search cutoff (`cutoff_sec` > 0)
    the rounds end at `SIDE_PROBE_SHARE` of it, and the last whole round
    decides. A side whose search ends at a stop of its own that more trials
    do not move (a row cap, a memory guard) ends the rounds too: the sides
    are compared as they were read. Returns the record: `side`, `reason`
    (`"saturated"`, `"projection"`, `"cutoff"`, `"ended"` or `"unread"`),
    `rounds`, each side's last reading and `probe_sec`.
    """
    started = time.perf_counter()
    sides = tuple(ranks)
    home = sides[0]
    least = min(ranks.values())
    share = float(cutoff_sec) * SIDE_PROBE_SHARE if cutoff_sec > 0.0 else 0.0

    def left() -> float:
        return share - (time.perf_counter() - started) if share > 0.0 else math.inf

    def work(side: str, reading: SideReading) -> float:
        return reading.projected_trials * ranks[side] ** 2

    def cheaper(readings: Mapping[str, SideReading]) -> str:
        return min(sides, key=lambda side: (work(side, readings[side]), side != home))

    whole: dict[str, SideReading] = {}
    rounds = 0
    budget = SIDE_FIRST_TRIALS
    side, reason = home, "unread"
    while True:
        readings: dict[str, SideReading] = {}
        stop_work: int | None = None  # the work on which a side stopped inside this round
        for name in sides:
            seconds = left()
            if seconds <= 0.0:
                break
            # The same elimination work on each side: a trial reduces `rank` rows by `rank` pivots.
            trials = (budget * least * least) // (ranks[name] * ranks[name])
            if stop_work is not None:
                # A stopped side is a whole search: this one wins only by stopping on less work, so it runs no further.
                trials = min(trials, stop_work // (ranks[name] * ranks[name]))
            effective_trials = max(1, trials)
            # Avoid repeating identical probes when rank asymmetry clamps `trials` to the same uncut budget.
            if name in whole and not whole[name].cut and whole[name].trials == effective_trials:
                reading = whole[name]
            else:
                reading = read_side(probe(name, effective_trials, seconds if math.isfinite(seconds) else 0.0))
            readings[name] = reading
            if reading.stopped and stop_work is None:
                stop_work = reading.trials * ranks[name] * ranks[name]
        if len(readings) < len(sides) or any(reading.cut for reading in readings.values()):
            # The cutoff's share ended inside this round: the last whole round decides.
            if whole and any(math.isfinite(reading.projected_trials) for reading in whole.values()):
                side, reason = cheaper(whole), "cutoff"
            break
        whole = readings
        rounds += 1
        stopped = [name for name in sides if readings[name].stopped]
        if stopped:
            side = min(stopped, key=lambda name: (readings[name].trials * ranks[name] ** 2, name != home))
            reason = "saturated"
            break
        if max(reading.hits_per_row for reading in readings.values()) >= SIDE_MIN_HITS_PER_ROW:
            side, reason = cheaper(readings), "projection"
            break
        if any(reading.ended for reading in readings.values()):
            # A larger round would end the same way, so this is all the rounds can read.
            if any(math.isfinite(reading.projected_trials) for reading in readings.values()):
                side, reason = cheaper(readings), "ended"
            break
        budget *= 2
    return {
        "side": side,
        "reason": reason,
        "rounds": rounds,
        "readings": {name: reading.record() for name, reading in whole.items()},
        "probe_sec": time.perf_counter() - started,
    }


__all__ = [
    "SIDE_FIRST_TRIALS",
    "SIDE_MIN_HITS_PER_ROW",
    "SIDE_PROBE_SHARE",
    "SideReading",
    "choose_side",
    "hits_to_stop",
    "occupancy_size",
    "read_side",
    "sampler_side",
    "sampler_side_enabled",
]
