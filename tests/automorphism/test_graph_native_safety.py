"""Native graph solver processes stay bounded and owned."""

import os
import subprocess
import sys

import pytest
from _code_fixtures import repo_code
from _test_paths import ROOT


def _require_native_graphs() -> None:
    pytest.importorskip("autkit._graph_aut_native")
    pytest.importorskip("autkit._graph_pipeline_native")


def _run_child(code: str, *arguments: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", code, *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"native graph child exited {result.returncode}\nstdout: {result.stdout}\nstderr: {result.stderr}"
    )


_CONCURRENT_CHILD = r"""
from concurrent.futures import ThreadPoolExecutor
import sys
import threading

import numpy as np
from autkit import _graph_aut_native as direct
from autkit import _graph_pipeline_native as fused

interfaces = sys.argv[1:3]
modes = sys.argv[3:5]
barrier = threading.Barrier(2, timeout=30)

def fixture(n):
    checks = np.zeros((n, n), dtype=np.int8)
    edges = []
    for i in range(n):
        checks[i, [i, (i + 1) % n]] = 1
        edges.extend([(i, n + i), ((i + 1) % n, n + i)])
    return checks, edges, [0] * n + [1] * n

def run(interface, mode, n):
    checks, edges, colors = fixture(n)
    if interface == 'direct':
        return direct.run_graph_automorphism(2 * n, np.asarray(edges, dtype=np.int32), np.asarray(colors, dtype=np.int32), 'nauty', mode, 256)
    return fused.run_graph_pipeline(checks, None, True, False, 0, True,
                                    'none', 'nauty', mode, 256, 0)

def validate(result, n, interface, mode):
    _, edges, colors = fixture(n)
    edge_set = {tuple(sorted(edge)) for edge in edges}
    assert result['status'] == 'ok', result
    assert result['order'] == str(2 * n), result
    assert result['order_is_approx'] is False, result
    assert result['generators_validated'] is True, result
    assert result['generators_rejected'] == 0, result
    generators = result['generators']
    for p in generators:
        assert sorted(p) == list(range(2 * n)), p
        assert all(colors[i] == colors[p[i]] for i in range(2 * n)), p
        assert {tuple(sorted((p[a], p[b]))) for a, b in edges} == edge_set, p
    # Independently close the returned generators. These colored cycles have
    # the known dihedral group D_n, so complete capture must give exactly 2*n.
    identity = tuple(range(2 * n))
    seen, pending = {identity}, [identity]
    while pending:
        p = pending.pop()
        for g in generators:
            product = tuple(g[i] for i in p)
            if product not in seen:
                seen.add(product)
                pending.append(product)
                assert len(seen) <= 2 * n
    assert len(seen) == 2 * n, result

sizes = [12, 16]
serial = [run(interfaces[i], modes[i], sizes[i]) for i in range(2)]
for i in range(2):
    validate(serial[i], sizes[i], interfaces[i], modes[i])

def worker(i):
    for _ in range(12):
        barrier.wait()
        result = run(interfaces[i], modes[i], sizes[i])
        validate(result, sizes[i], interfaces[i], modes[i])
        for key in ('order', 'n_vertices', 'n_edges'):
            assert result[key] == serial[i][key]

with ThreadPoolExecutor(2) as pool:
    list(pool.map(worker, range(2)))
"""


@pytest.mark.parametrize(
    ("interfaces", "modes"),
    [
        (("direct", "direct"), ("traces", "traces")),
        (("fused", "fused"), ("dense", "dense")),
        (("direct", "fused"), ("dense", "traces")),
        (("fused", "direct"), ("dense", "traces")),
    ],
)
def test_concurrent_native_graph_solvers(interfaces: tuple[str, str], modes: tuple[str, str]) -> None:
    _require_native_graphs()
    _run_child(_CONCURRENT_CHILD, *interfaces, *modes)


_FORK_CHILD = r"""
import os
import sys
import threading

import numpy as np
from autkit import _graph_aut_native as direct
from autkit import _graph_pipeline_native as fused
from autkit.runtime import _native_graph_lock as ownership

# Initialize both interfaces before fork to detect a cached parent lock too.
assert direct.run_graph_automorphism(4, np.zeros((0, 2), dtype=np.int32), np.zeros(4, dtype=np.int32), 'nauty', 'traces', 256)['order'] == '24'
assert fused.run_graph_pipeline(np.zeros((0, 4), dtype=np.int8), None, False, True, 0, True, 'none', 'nauty', 'dense', 256, 0)['order'] == '24'

# A different thread holds the shared owner when fork begins. The before-fork
# handler must wait for it, and the child must fetch a fresh unlocked owner.
held = threading.Event()
fork_started = threading.Event()
old_lock = ownership._solver_lock
def hold():
    with old_lock:
        held.set()
        assert fork_started.wait(30), 'fork preparation never started'
holder = threading.Thread(target=hold)
holder.start()
assert held.wait(30), 'holder never acquired solver lock'
# Before-fork callbacks run in reverse registration order, so this releases
# the holder only after fork preparation has begun.
os.register_at_fork(before=fork_started.set)
pid = os.fork()
if pid == 0:
    try:
        assert ownership._solver_lock is not old_lock
        assert not ownership._solver_lock.locked()
        checks = np.zeros((0, 4), dtype=np.int8)
        result = fused.run_graph_pipeline(checks, None, False, True, 0, True, 'none', 'nauty', 'traces', 256, 0)
        assert result['status'] == 'ok' and result['order'] == '24', result
        result = direct.run_graph_automorphism(4, np.zeros((0, 2), dtype=np.int32), np.zeros(4, dtype=np.int32), 'nauty', 'dense', 256)
        assert result['status'] == 'ok' and result['order'] == '24', result
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)
    os._exit(0)
holder.join(30)
assert not holder.is_alive()
assert not ownership._solver_lock.locked()
waited, status = os.waitpid(pid, 0)
assert waited == pid and os.waitstatus_to_exitcode(status) == 0, status
assert direct.run_graph_automorphism(4, np.zeros((0, 2), dtype=np.int32), np.zeros(4, dtype=np.int32), 'nauty', 'traces', 256)['order'] == '24'
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork is unavailable")
def test_native_graph_solver_ownership_after_fork() -> None:
    _require_native_graphs()
    _run_child(_FORK_CHILD)


_DEADLINE_CHILD = r"""
import sys
import time

import numpy as np
from autkit import _graph_aut_native as direct
from autkit.automorphism import graph_automorphism_backends as gab
from autkit.runtime.deadline import DeadlineExceeded, call_deadline


def multipede(m, seed=0):
    # Gurevich-Shelah multipede: a foot pair per v, an even-parity gadget per random triple of feet. Its XOR
    # constraints defeat refinement, so Traces branches through many search-tree stages.
    rng = np.random.default_rng(seed)
    colors, edges, nv = [v for v in range(m) for _ in range(2)], [], 2 * m
    for w in range(m):
        trio = rng.choice(m, 3, replace=False)
        for mask in (0, 3, 5, 6):
            colors.append(m + w)
            edges += [(nv, 2 * v + ((mask >> i) & 1)) for i, v in enumerate(trio)]
            nv += 1
    return nv, np.asarray(edges, dtype=np.int32), np.asarray(colors, dtype=np.int32)


def cfi(k, seed=0):
    # Cai-Furer-Immerman gadgets over a random cubic graph: easy for Traces, slow for dense nauty.
    rng = np.random.default_rng(seed)
    while True:
        pairs = rng.permutation(np.repeat(np.arange(k), 3)).reshape(-1, 2)
        if np.all(pairs[:, 0] != pairs[:, 1]) and len({tuple(sorted(p)) for p in pairs.tolist()}) == len(pairs):
            break
    ends = {v: [] for v in range(k)}
    for e, (u, v) in enumerate(pairs.tolist()):
        ends[u].append(e)
        ends[v].append(e)
    foot, colors, edges = {}, [], []
    for v in range(k):
        for e in ends[v]:
            for bit in (0, 1):
                foot[v, e, bit] = len(colors)
                colors.append(1)
        for mask in (0, 3, 5, 6):
            edges += [(len(colors), foot[v, e, (mask >> i) & 1]) for i, e in enumerate(ends[v])]
            colors.append(0)
    for e, (u, v) in enumerate(pairs.tolist()):
        edges += [(foot[u, e, bit], foot[v, e, bit]) for bit in (0, 1)]
    return len(colors), np.asarray(edges, dtype=np.int32), np.asarray(colors, dtype=np.int32)


def bounded(graph, mode, seconds):
    try:
        with call_deadline(seconds):
            return gab.run_nauty_automorphism(*graph, mode=mode)
    except DeadlineExceeded:
        return None


mode = sys.argv[1]
hard, easy = (multipede(160), multipede(100)) if mode == 'traces' else (cfi(400), cfi(60))

# Under a deadline these graphs are wider than the in-process limit: the search runs in the helper, which is killed
# at the deadline, so nothing in this process writes nauty's kill request.
in_process = direct.run_graph_automorphism
def refuse(*_args, **_kwargs):
    raise AssertionError("a deadline-bounded search of a wide graph ran in process")
gab._graph_aut_nb = type("Refuse", (), {"run_graph_automorphism": staticmethod(refuse)})
started = time.perf_counter()
assert bounded(hard, mode, 1.0) is None
elapsed = time.perf_counter() - started
assert elapsed < 3.0, elapsed
easy_order = bounded(easy, 'traces', 30.0)['order']
assert bounded(easy, mode, 30.0)['order'] == easy_order

# Without a deadline the in-process search runs to completion.
gab._graph_aut_nb = direct
assert gab.run_nauty_automorphism(*easy, mode=mode)['order'] == easy_order
if mode == 'traces':
    assert easy_order == '256'
    assert in_process(*hard, 'nauty', 'dense', 256)['order'] == '32768'
"""


@pytest.mark.parametrize("mode", ["traces", "dense"])
def test_a_graph_search_stops_at_its_deadline(mode: str) -> None:
    _require_native_graphs()
    _run_child(_DEADLINE_CHILD, mode)


_LOCK_DEADLINE_CHILD = r"""
import threading
import time

import numpy as np
from autkit import _graph_aut_native as direct
from autkit.runtime import _native_graph_lock

edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32)
colors = np.zeros(4, dtype=np.int32)
held, release = threading.Event(), threading.Event()

def holder():
    with _native_graph_lock._solver_lock:
        held.set()
        release.wait(10)

thread = threading.Thread(target=holder)
thread.start()
held.wait(10)
started = time.perf_counter()
waited = direct.run_graph_automorphism(4, edges, colors, 'nauty', 'traces', 256, 0.05)
elapsed = time.perf_counter() - started
release.set()
thread.join(10)
assert waited['status'] == 'timeout' and 'order' not in waited, waited
assert elapsed < 0.5, elapsed
assert direct.run_graph_automorphism(4, edges, colors, 'nauty', 'traces', 256, 0.05)['order'] == '2'
"""


def test_waiting_for_the_solver_lock_stops_at_the_deadline() -> None:
    # Another search holds the solver lock: a bounded in-process call gives up at its deadline instead of waiting.
    _require_native_graphs()
    _run_child(_LOCK_DEADLINE_CHILD)


@pytest.mark.slow
def test_a_large_support_graph_search_stops_at_the_call_deadline() -> None:
    # The two lightest classes of the [48,24] code, 17296 words of weight 12 and 535095 of weight 16, supplied as rows,
    # give a support graph of 552439 vertices and about 8.8M edges. Traces runs on it far longer than the timer (it
    # has not finished after 150 s): under a deadline the search runs in the helper, which is stopped at the deadline.
    # A search finds no such graph by itself: it feeds only the rank-building weight-12 class, which Traces solves in
    # seconds, so the large graph comes from supplied rows.
    import time

    import autkit

    matrix = repo_code("codetables_gf2/n48k24")["g"]
    _payload, rows = autkit.find_low_weight_codewords(
        matrix, low_weight_method="bz", low_weight_class_count=2, threads=2
    )
    assert rows.shape == (17296 + 535095, 48)
    started = time.perf_counter()
    result = autkit.find_code_automorphisms(
        matrix, kind="classical", backend="traces", vectors=rows, threads=2, timeout_sec=20
    )
    elapsed = time.perf_counter() - started
    assert result["status"] == "timeout"
    assert elapsed < 25.0, elapsed
