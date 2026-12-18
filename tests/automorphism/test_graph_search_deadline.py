"""A started in-process Traces or nauty search stops at the call deadline, and an untimed one runs to its end."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from _timing import NO_WORK_TIMER, assert_ends_by_timer, wall_seconds

from autkit.automorphism import graph_automorphism_backends as gab
from autkit.runtime.deadline import DeadlineExceeded, call_deadline

_native = gab._graph_native("_graph_aut_nb")
pytestmark = pytest.mark.skipif(_native is None, reason="native graph_aut module not built")


def _cfi(base_vertices: int, seed: int) -> tuple[int, np.ndarray, np.ndarray]:
    """A twisted Cai-Furer-Immerman graph over a random cubic graph: 10 vertices per base vertex.

    Dense nauty searches these for long: 1200 vertices take it about 7 s, 200 about 20 ms.
    """
    rng = np.random.default_rng(seed)
    while True:
        stubs = np.repeat(np.arange(base_vertices), 3)
        rng.shuffle(stubs)
        base = [tuple(sorted(map(int, pair))) for pair in stubs.reshape(-1, 2)]
        if all(a != b for a, b in base) and len(set(base)) == len(base):
            break
    incident: dict[int, list[int]] = {v: [] for v in range(base_vertices)}
    for k, (a, b) in enumerate(base):
        incident[a].append(k)
        incident[b].append(k)
    ids: dict[tuple[object, ...], int] = {}
    edges: list[tuple[int, int]] = []
    for v, inc in incident.items():
        for bits in itertools.product((0, 1), repeat=3):
            if sum(bits) % 2 == 0:
                middle = ids.setdefault(("m", v, bits), len(ids))
                edges.extend((middle, ids.setdefault(("e", v, k, b), len(ids))) for k, b in zip(inc, bits, strict=True))
    for k, (a, b) in enumerate(base):
        for bit in (0, 1):
            edges.append(
                (ids.setdefault(("e", a, k, bit), len(ids)), ids.setdefault(("e", b, k, bit ^ (k == 0)), len(ids)))
            )
    n = len(ids)
    return n, gab._valid_edges(edges, n), gab._int32_colors([0] * n, n)


def _search(graph: tuple[int, np.ndarray, np.ndarray], limit: float) -> dict[str, object]:
    n, edges, colors = graph
    return dict(_native.run_graph_automorphism(n, edges, colors, "nauty", "dense", 0, limit))


def test_a_started_dense_search_stops_at_its_deadline() -> None:
    # The search alone runs for seconds; a 0.5 s deadline stops it soon after, and a search right after it is whole.
    hard = _cfi(120, 1)

    def cut(limit: float) -> float:
        payload, seconds = wall_seconds(lambda: _search(hard, limit))
        assert payload["status"] == "timeout"
        return seconds

    assert_ends_by_timer(lambda: cut(0.5), 0.5, slack=0.25, no_work=lambda: cut(NO_WORK_TIMER), label="dense search")
    after = _search(_cfi(20, 1), 0.0)
    assert (after["status"], after["order"]) == ("ok", "2048")


def test_a_search_cut_in_process_is_a_call_timeout(monkeypatch) -> None:
    # The in-process route, opened to this graph: the cut search is the call's DeadlineExceeded, which the facade
    # reports as a timeout, and it ends near the deadline, not seconds later.
    monkeypatch.setattr(gab, "IN_PROCESS_EXACT_MAX_DEGREE", 1 << 20)
    n, edges, colors = _cfi(120, 1)

    def cut(limit: float) -> float:
        def run() -> None:
            with pytest.raises(DeadlineExceeded), call_deadline(limit):
                gab.run_nauty_automorphism(n, edges, colors.tolist(), mode="dense", capture_generators=False)

        return wall_seconds(run)[1]

    assert_ends_by_timer(lambda: cut(0.3), 0.3, slack=0.25, no_work=lambda: cut(NO_WORK_TIMER), label="route")


def test_timed_searches_that_finish_give_the_untimed_group() -> None:
    graph = _cfi(20, 1)
    whole = _search(graph, 0.0)
    for _ in range(20):
        timed = _search(graph, 30.0)
        assert (timed["status"], timed["order"]) == ("ok", whole["order"])


# The parent runs the timer thread on purpose: Python warns about forking a threaded process.
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_forked_child_stops_its_own_timed_search() -> None:
    # The parent's timer thread does not survive fork(): the child starts its own on its first timed search.
    import os
    import time

    hard = _cfi(120, 1)
    assert _search(_cfi(20, 1), 30.0)["status"] == "ok"  # the parent's timer thread is running
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child reports through its exit status
        started = time.monotonic()
        payload = _search(hard, 0.3)
        os._exit(0 if payload["status"] == "timeout" and time.monotonic() - started < 2.0 else 1)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
