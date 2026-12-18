"""The depth-one search of the `depth-one` gate family.

`depth_one_t` finds a logical operator of Clifford-hierarchy level `t` of a CSS
code implemented by one layer of controlled-phase gates on disjoint qubit
sets, on the native depth-one backend.

The search embeds the code in the family of every qubit subset of weight 1..t.
Each subset is identified by its rank in that family (weights descending,
reversed lexicographic order within a weight), so the family is never stored
as a support matrix; the native helpers rank, unrank and transform over it.
"""

from __future__ import annotations

import math
import tempfile
from typing import Any

import numpy as np

from .._linalg._integer_matrix import ZMat, bin2Set
from .._linalg._xcp_algebra import uLEV
from ..automorphism.native_runtime import _run_json_cmd
from ..bindings import _runtime as _binding_runtime
from ..runtime.deadline import DeadlineExceeded, remaining_sec
from .css_logical import (
    CommMethodData,
    DiagLOActionsData,
    _coerce_int_matrix,
    _cp2str,
    _css_logical_comm_native,
    _css_logical_runtime_path,
    _howell_form,
    _write_int_matrix_native,
)


def _coerce_int_vector(data, *, length: int | None = None, dtype=np.int64) -> np.ndarray:
    """Coerce one JSON vector payload to a 1D integer NumPy array."""
    arr = np.asarray(data, dtype=dtype)
    if arr.size == 0:
        n = 0 if length is None else int(length)
        return np.zeros(n, dtype=dtype)
    arr = arr.reshape(-1)
    if length is not None and arr.shape[0] != int(length):
        raise ValueError(f"unexpected payload length {arr.shape[0]}; expected {int(length)}")
    return arr


# action2CP and depth_one_t are adapted from CSSLO
# (https://github.com/m-webster/CSSLO) by Mark Webster, who licenses this code
# to autkit under the MIT License.
def action2CP(vList, pVec, N):
    """Return the CP vector whose phase action matches `pVec` on `vList`."""
    qVec = ZMat(pVec).copy()
    for i in range(len(qVec)):
        v, phase = vList[i], qVec[i]
        if phase > 0:
            ix = uLEV(v, vList)
            qVec = np.mod(qVec - phase * ix, N)
            qVec[i] = phase
    return qVec


def _support_count(n: int, t: int) -> int:
    """Return the number of qubit subsets of weight 1..`t` of `n` qubits."""
    return sum(math.comb(int(n), k) for k in range(1, min(int(n), int(t)) + 1))


def _support_native() -> Any:
    """Return the native extension that ranks and transforms the support family."""
    module = _css_logical_comm_native()
    if module is None:
        raise ImportError(f"autkit._css_logical_comm_native is not built; {_binding_runtime.NATIVE_REBUILD_HINT}")
    return module


def _support_embed(rows, t: int) -> np.ndarray:
    """Return the binary rows embedded in the support family of weight 1..`t`.

    Entry `(r, s)` is the parity of row `r` on support `s`, the GF(2) product of
    `rows` with the transposed support matrix.
    """
    arr = np.ascontiguousarray(np.asarray(rows, dtype=np.int8))
    try:
        return _support_native()._support_embed(arr, int(t), remaining_sec() or 0.0)
    except TimeoutError as exc:
        raise DeadlineExceeded(str(exc)) from exc


def _support_cp_rp(q, n: int, t: int, *, from_cp: bool) -> np.ndarray:
    """Convert coefficient rows over the support family between CP and RP form.

    Args:
        q: Integer rows, one entry per support of weight 1..`t` of `n` qubits.
        n: Qubit count.
        t: Largest support weight; the result is reduced modulo `2**(t + 1)`.
        from_cp: `True` converts CP to RP coefficients, `False` RP to CP.

    Returns:
        The converted `int64` rows. Each support `u` adds to every nonempty
        subset `v` of it, with sign `(-1)**(|v| + 1)`, the term
        `floor(2 q[u] / 2**|u|)` from CP or `q[u] 2**(|v| - 1)` from RP.
    """
    arr = np.ascontiguousarray(np.asarray(q, dtype=np.int64).reshape(-1, _support_count(n, t)))
    try:
        return _support_native()._support_cp_rp(arr, int(n), int(t), bool(from_cp), remaining_sec() or 0.0)
    except TimeoutError as exc:
        raise DeadlineExceeded(str(exc)) from exc


def _support_rows(ids, n: int, t: int) -> np.ndarray:
    """Return the binary support rows of the support ranks `ids`."""
    arr = np.ascontiguousarray(np.asarray(ids, dtype=np.int64).reshape(-1))
    try:
        return _support_native()._support_rows(arr, int(n), int(t), remaining_sec() or 0.0)
    except TimeoutError as exc:
        raise DeadlineExceeded(str(exc)) from exc


def _support_partition(q_vec, n: int, t: int) -> list[list[int]]:
    """Return the qubit partition of the gate layer with coefficients `q_vec`.

    The supports with nonzero coefficient come first, in rank order, then every
    qubit they leave uncovered as a singleton.
    """
    rows = _support_rows(np.flatnonzero(np.asarray(q_vec)), n, t)
    covered = rows.sum(axis=0, dtype=np.int64)
    return [bin2Set(v) for v in rows] + [[i] for i in bin2Set(1 - covered)]


def _support_cp2str(q_vec, n: int, t: int, modulus: int) -> str:
    """Format the CP operator with coefficients `q_vec` over the support family."""
    q = np.asarray(q_vec).reshape(-1)
    ids = np.flatnonzero(q > 0)
    return _cp2str(q[ids], _support_rows(ids, n, t), modulus)


def _depth_one_native_search_payload(
    KL,
    qVec,
    n_qubits: int,
    t: int,
    N: int,
    *,
    threads: int = 0,
    tmp_dir: str | None = None,
) -> dict[str, object]:
    """Run the native depth-one helper (bounded by the call deadline) and return its JSON payload.

    The helper's input files go under `tmp_dir` (`None`: the system temporary directory).
    """
    exe = _css_logical_runtime_path("css_logical_depth1")
    with tempfile.TemporaryDirectory(prefix="css_logical_depth1_", dir=tmp_dir) as td:
        kl_path = f"{td}/kl.imat"
        q_path = f"{td}/q.imat"
        _write_int_matrix_native(kl_path, KL)
        _write_int_matrix_native(q_path, np.asarray(qVec, dtype=np.int64).reshape(1, -1))
        cmd = [
            exe,
            "--kl",
            kl_path,
            "--q",
            q_path,
            "--support-n",
            str(int(n_qubits)),
            "--support-t",
            str(int(t)),
            "--n",
            str(int(N)),
            "--threads",
            str(max(0, int(threads))),
            "--profile",
            "--quiet",
        ]
        payload = _run_json_cmd(cmd)
        payload["backend_impl"] = "css_logical_depth1"
        return dict(payload)


def DepthOneSearchData(KL, qVec, n_qubits: int, t: int, N, threads: int = 0, tmp_dir: str | None = None):
    """Return structured search data from the native depth-one backend.

    `KL` and `qVec` have one column per support of weight 1..`t` of `n_qubits`
    qubits, in support-rank order.
    """
    count = _support_count(n_qubits, t)
    KL_arr = _coerce_int_matrix(KL, width=count, dtype=np.int64)
    q_arr = _coerce_int_vector(qVec, length=count, dtype=np.int64)
    payload = _depth_one_native_search_payload(
        KL_arr,
        q_arr,
        int(n_qubits),
        int(t),
        int(N),
        threads=int(threads),
        tmp_dir=tmp_dir,
    )
    found = bool(payload.get("found", False))
    solution = _coerce_int_vector(
        payload.get("solution_qvec", []),
        length=count if found else None,
        dtype=np.int64,
    )
    return {
        "found": bool(found),
        "solution_qvec": solution if found else np.zeros(count, dtype=np.int64),
        "backend_impl": str(payload.get("backend_impl", "css_logical_depth1")),
        "profile": {
            "total_sec": float(payload.get("total_sec", 0.0)),
            "nodes_popped": int(payload.get("nodes_popped", 0)),
            "states_enqueued": int(payload.get("states_enqueued", 0)),
            "max_queue": int(payload.get("max_queue", 0)),
            "threads_used": int(payload.get("threads_used", 1)),
        },
    }


def _depth_one_prepare(SX, LX, t=2, threads: int = 0, tmp_dir: str | None = None):
    """Build the embedded-code context reused by depth-one searches."""
    SX = (np.asarray(SX, dtype=np.int8) & 1).astype(np.int8, copy=False)
    LX = (np.asarray(LX, dtype=np.int8) & 1).astype(np.int8, copy=False)
    if SX.ndim == 1:
        SX = SX.reshape(1, -1) if SX.size > 0 else np.zeros((0, 0), dtype=np.int8)
    if LX.ndim == 1:
        LX = LX.reshape(1, -1) if LX.size > 0 else np.zeros((0, SX.shape[1]), dtype=np.int8)
    if SX.ndim != 2 or LX.ndim != 2 or SX.shape[1] != LX.shape[1]:
        raise ValueError(f"SX/LX shape mismatch: {SX.shape} vs {LX.shape}")
    n = int(SX.shape[1])
    level = int(t)
    modulus = 1 << level
    embedded = _support_embed(np.concatenate((SX, LX)), level)
    SX_V, LX_V = embedded[: len(SX)], embedded[len(SX) :]
    comm_data = CommMethodData(
        SX_V,
        LX_V,
        None,
        level,
        compact=False,
        threads=int(threads),
        tmp_dir=tmp_dir,
        strings=False,
        action_storage="dense",
    )
    K_L = ZMat(comm_data["K_L"])
    qList = ZMat(comm_data["q_list"])
    VL = ZMat(comm_data["V"])
    K_M = ZMat(comm_data["K_M"])
    return {
        "SX": SX,
        "LX": LX,
        "t": int(level),
        "N": int(modulus),
        "n": n,
        "support_count": _support_count(n, level),
        "SX_V": SX_V,
        "LX_V": LX_V,
        "comm_data": comm_data,
        "K_L": K_L,
        "q_list": qList,
        "VL": VL,
        "K_M": K_M,
    }


def _level_t_basis(
    k_l: np.ndarray, q_list: np.ndarray, vl: np.ndarray, level: int, modulus: int
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Reduce `(k_l, q_list)` so rows of hierarchy `level` have independent GF(2) top-level signatures.

    Every logical CP vector `q` at hierarchy `level` satisfies `2**(w - 1) | q[c]`
    on a weight-`w` monomial `vl[c]`, and reaches `level` on `c` iff
    `(q[c] >> (w - 1)) & 1 == 1` (`1 <= w <= level`). Forward GF(2) elimination
    over those binary signatures subtracts integer rows modulo `modulus`, leaving
    echelon pivot rows `j` whose signatures are independent; the other rows have
    none and lie below `level`.

    The cosets `CPKL[j] + span(CPKL[-j], CPKM)` contain every level-`t` depth-one
    operator up to an odd rescaling. The signature is linear modulo 2, so such an
    operator has an odd coefficient `c` on some pivot row `j`, and `c` is a unit
    modulo `modulus`. Multiplying its phase vector by `c**-1` keeps every nonzero
    term nonzero (so the same disjoint supports, a depth-one layer), keeps it
    logical (the constraints are linear) and at `level` (an odd factor keeps each
    term's 2-adic valuation), and puts it in coset `j`. Searching every pivot coset
    therefore finds a depth-one layer whenever one exists; for example, `T**3` on
    one qubit is found as `T`.
    """
    k = np.array(k_l, dtype=np.int64, copy=True)
    q = np.array(q_list, dtype=np.int64, copy=True)
    v = np.asarray(vl, dtype=np.int8)
    if q.size == 0 or v.size == 0:
        return k, q, []
    weights = v.sum(axis=1)
    valid = (weights >= 1) & (weights <= int(level))
    if not np.any(valid):
        return k, q, []
    sig = np.zeros((q.shape[0], v.shape[0]), dtype=np.uint8)
    shifts = (weights[valid] - 1).astype(np.int64)
    sig[:, valid] = (((q[:, valid] % int(modulus)) >> shifts) & 1).astype(np.uint8)
    pivots: list[int] = []
    for row in range(int(sig.shape[0])):
        nz = np.flatnonzero(sig[row])
        if not nz.size:
            continue
        col = int(nz[0])
        pivots.append(row)
        for below in range(row + 1, int(sig.shape[0])):
            if sig[below, col]:
                sig[below] ^= sig[row]
                q[below] = (q[below] - q[row]) % int(modulus)
                k[below] = (k[below] - k[row]) % int(modulus)
    return k, q, pivots


def depth_one_t(SX, LX, t=2, search_threads: int = 0, tmp_dir: str | None = None) -> dict[str, object]:
    """Run the exact native depth-one search and return its result payload.

    Args:
        SX: X checks of the CSS code.
        LX: X logicals of the CSS code.
        t: Clifford-hierarchy level of the target logical operator.
        search_threads: Worker count of the preparation and the search; `0`
            sizes it by the CPU limits, `-1` takes every hardware thread. Every
            count returns the single-worker result (the first solution of its order).
        tmp_dir: Scratch root of the native helpers' input files; `None` uses the system
            temporary directory.

    Returns:
        `status` (`ok`, `no_level_t_operator` or `no_solution`), `found`,
        `level`, the qubit `partition` of the gate layer, the
        `physical_operator` and its `logical_action` as compact CP text,
        and the backend profiles.
    """
    from ..runtime._thread_budget import _resolve_worker_threads

    # `0` is sized here, by the hardware/cgroup/affinity limits, for both the
    # preparation and the search.
    resolved_threads = _resolve_worker_threads(search_threads)
    prep = _depth_one_prepare(SX, LX, t=int(t), threads=resolved_threads, tmp_dir=tmp_dir)
    n = int(prep["n"])
    embedding_shape = [int(prep["support_count"]), n]
    SX_V = prep["SX_V"]
    LX_V = prep["LX_V"]
    comm_data = dict(prep["comm_data"])
    K_L = ZMat(prep["K_L"])
    qList = ZMat(prep["q_list"])
    VL = ZMat(prep["VL"])
    K_M = ZMat(prep["K_M"])
    level = int(prep["t"])
    N = int(prep["N"])
    action_rep = str(comm_data.get("logical_action_representation") or "dense_cp_v1")
    if action_rep != "dense_cp_v1":
        raise RuntimeError(
            f"depth_one_t requires dense_cp_v1 logical actions, got {action_rep!r}; "
            "the dense logical action table was not materialized at this size"
        )
    K_L, qList, level_ix = _level_t_basis(K_L, qList, VL, level, N)
    if not level_ix:
        return {
            "status": "no_level_t_operator",
            "found": False,
            "level": int(level),
            "partition": [],
            "physical_operator": "",
            "logical_action": "",
            "search_backend_impl": "",
            "search_profile": {},
            "comm_backend_impl": str(comm_data.get("backend_impl", "css_logical_comm")),
            "comm_backend_profile": comm_data.get("backend_profile", {}),
            "diag_backend_impl": str(comm_data.get("diag_action_backend", "css_logical_comm")),
            "diag_backend_profile": comm_data.get("diag_action_profile", {}),
            "embedded_shape": [int(x) for x in SX_V.shape],
            "embedding_shape": embedding_shape,
        }

    CPKM = _support_cp_rp(2 * K_M, n, level, from_cp=False)
    CPKL = _support_cp_rp(2 * K_L, n, level, from_cp=False)
    target = _cp2str(2 * qList[level_ix[0]], VL, N).strip()
    total_profile: dict[str, float | int] = {
        "total_sec": 0.0,
        "nodes_popped": 0,
        "states_enqueued": 0,
        "max_queue": 0,
        "threads_used": 1,
    }
    backend_impl = "css_logical_depth1"

    for j in level_ix:
        remaining_sec()
        qCP = CPKL[j]
        CPKL_H = _howell_form(np.concatenate((np.delete(CPKL, j, axis=0), CPKM)), 2 * N)
        search_data = DepthOneSearchData(
            CPKL_H,
            qCP,
            n,
            level,
            N,
            threads=resolved_threads,
            tmp_dir=tmp_dir,
        )
        backend_impl = str(search_data.get("backend_impl", backend_impl))
        prof = search_data.get("profile", {})
        total_profile["total_sec"] = float(total_profile["total_sec"]) + float(prof.get("total_sec", 0.0))
        total_profile["nodes_popped"] = int(total_profile["nodes_popped"]) + int(prof.get("nodes_popped", 0))
        total_profile["states_enqueued"] = int(total_profile["states_enqueued"]) + int(prof.get("states_enqueued", 0))
        total_profile["max_queue"] = max(int(total_profile["max_queue"]), int(prof.get("max_queue", 0)))
        total_profile["threads_used"] = max(int(total_profile["threads_used"]), int(prof.get("threads_used", 1)))
        sol = search_data["solution_qvec"] if bool(search_data.get("found", False)) else False
        if sol is not False and sol is not None and len(sol) > 0:
            partition = _support_partition(sol, n, level)
            op = _support_cp2str(sol, n, level, N).strip()
            qRP = _support_cp_rp(sol, n, level, from_cp=True)[0]
            diag = DiagLOActionsData([qRP // 2], LX_V, N, threads=resolved_threads, tmp_dir=tmp_dir)
            logical_action = _cp2str(ZMat(diag["cp_vectors"][0]) * 2, ZMat(diag["v_list"]), N).strip()
            return {
                "status": "ok",
                "found": True,
                "level": int(level),
                "partition": [list(map(int, cyc)) for cyc in partition],
                "physical_operator": str(op).strip(),
                "logical_action": str(logical_action).strip(),
                "search_backend_impl": backend_impl,
                "search_profile": dict(total_profile),
                "comm_backend_impl": str(comm_data.get("backend_impl", "css_logical_comm")),
                "comm_backend_profile": comm_data.get("backend_profile", {}),
                "diag_backend_impl": str(comm_data.get("diag_action_backend", "css_logical_comm")),
                "diag_backend_profile": comm_data.get("diag_action_profile", {}),
                "embedded_shape": [int(x) for x in SX_V.shape],
                "embedding_shape": embedding_shape,
            }

    return {
        "status": "no_solution",
        "found": False,
        "level": int(level),
        "partition": [],
        "physical_operator": "",
        "logical_action": str(target).strip(),
        "search_backend_impl": backend_impl,
        "search_profile": dict(total_profile),
        "comm_backend_impl": str(comm_data.get("backend_impl", "css_logical_comm")),
        "comm_backend_profile": comm_data.get("backend_profile", {}),
        "diag_backend_impl": str(comm_data.get("diag_action_backend", "css_logical_comm")),
        "diag_backend_profile": comm_data.get("diag_action_profile", {}),
        "embedded_shape": [int(x) for x in SX_V.shape],
        "embedding_shape": embedding_shape,
    }
