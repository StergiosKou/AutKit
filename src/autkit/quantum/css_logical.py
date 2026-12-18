"""Native CSS logical-operator search: diagonal actions, commutator data, and reports.

Each helper runs the native C++ kernel in-process when its extension is built
and no call deadline applies. The kernel cannot stop mid-run, and its work
grows with the level and the logical dimension, so under a deadline every call
runs through the matching helper executable instead, which the deadline can
stop.

Adapted from CSSLO (https://github.com/m-webster/CSSLO) by Mark Webster, who
licenses this code to autkit under the MIT License.
"""

from __future__ import annotations

import math
import os
import re
import struct
import tempfile
from collections.abc import Sequence
from typing import Any

import numpy as np

from .._linalg.gf2_matmul import gf2_matmul
from ..automorphism.native_runtime import _run_json_cmd
from ..bindings import _runtime as _binding_runtime
from ..matrix_io import coerce_binary_matrix
from ..runtime._thread_budget import _resolve_forwarded_threads
from ..runtime.deadline import remaining_sec
from ..runtime.matrix_runtime_io import write_native_matrix

_BINARY_INT_MATRIX_MAGIC = b"CIM1IMAT"
_BINARY_INT_MATRIX_HEADER = struct.Struct("<8sQQ")


def _css_logical_comm_native() -> Any:
    """Return the native CSS-logical commutator extension, or `None` when it is not built."""
    return _binding_runtime.load_native("_css_logical_comm_native")


def _css_logical_diag_native() -> Any:
    """Return the native CSS-logical diagonal extension, or `None` when it is not built."""
    return _binding_runtime.load_native("_css_logical_diag_native")


def _css_logical_comm_extension_available() -> bool:
    """Return whether the native CSS-logical commutator extension may be used in-process."""
    return _css_logical_comm_native() is not None


def _css_logical_diag_extension_available() -> bool:
    """Return whether the native CSS-logical diagonal extension may be used in-process."""
    return _css_logical_diag_native() is not None


def _css_logical_runtime_path(helper_name: str) -> str:
    """The package's own CSS-logical helper executable; a missing one raises `FileNotFoundError`."""
    resolved = _binding_runtime.resolve_cmd_path(helper_name)
    _binding_runtime.assert_executable_available(tool=helper_name, requested=helper_name, resolved=resolved)
    return resolved


def _write_binary_matrix_native(path: str, matrix) -> None:
    """Write one GF(2) matrix in the native matrix format."""
    arr = (np.asarray(matrix, dtype=np.int8) & 1).astype(np.int8, copy=False)
    if arr.ndim == 1 and arr.size == 0:
        arr = np.zeros((0, 0), dtype=np.int8)
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError("binary matrix must be 1D or 2D")
    write_native_matrix(str(path), arr, prefer_binary_suffix=True)


def _write_int_matrix_native(path: str, matrix) -> None:
    """Write one integer matrix for native CSS-logical diagonal-action helpers."""
    arr = np.asarray(matrix, dtype=np.int64)
    if arr.ndim == 1 and arr.size == 0:
        arr = np.zeros((0, 0), dtype=np.int64)
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError("integer matrix must be 1D or 2D")
    rows, cols = arr.shape
    if str(path).strip().lower().endswith(".imat"):
        with open(path, "wb") as handle:
            handle.write(_BINARY_INT_MATRIX_HEADER.pack(_BINARY_INT_MATRIX_MAGIC, int(rows), int(cols)))
            if rows > 0 and cols > 0:
                handle.write(np.ascontiguousarray(arr, dtype="<i8").tobytes(order="C"))
        return
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"{rows} {cols}\n")
        for row in arr:
            handle.write(" ".join(str(int(value)) for value in row))
            handle.write("\n")


def _coerce_int_matrix(data, *, width: int | None = None, dtype=np.int64) -> np.ndarray:
    """Coerce one JSON matrix payload to a 2D integer NumPy array."""
    arr = np.asarray(data, dtype=dtype)
    if arr.size == 0:
        w = 0 if width is None else int(width)
        return np.zeros((0, w), dtype=dtype)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError("expected 2D matrix payload")
    if width is not None and arr.shape[1] != int(width):
        raise ValueError(f"unexpected payload width {arr.shape[1]}; expected {int(width)}")
    return arr


def _payload_int(payload: dict[str, object], key: str, default: int) -> int:
    """Read one integer-like JSON payload field without leaking `object` typing."""
    return int(str(payload.get(key, default)))


def _payload_float(payload: dict[str, object], key: str, default: float) -> float:
    """Read one float-like JSON payload field without leaking `object` typing."""
    return float(str(payload.get(key, default)))


def _diag_actions_native_payload(
    lz,
    lx,
    modulus: int,
    *,
    emit_phase_vectors: bool = True,
    profile: bool = False,
    action_storage: str = "auto",
    threads: int = 0,
    tmp_dir: str | None = None,
) -> dict[str, object]:
    """Run the native CSS-logical diagonal-action helper; the helper's input files go under `tmp_dir`.

    `threads` follows the shared spelling (an exact integer: `0` keeps the
    runtime default, `-1` uses every hardware thread); anything else raises
    `ValueError` before the helper runs.
    """
    threads = _resolve_forwarded_threads(threads)
    lz_arr = np.ascontiguousarray(np.asarray(lz, dtype=np.int64))
    lx_arr = np.ascontiguousarray((np.asarray(lx, dtype=np.int8) & 1).astype(np.int8, copy=False))
    # The in-process kernel cannot stop mid-run: under a deadline it is the killable helper.
    if _css_logical_diag_extension_available() and remaining_sec() is None:
        try:
            module = _css_logical_diag_native()
            payload = module.run_diag(
                lz_arr,
                lx_arr,
                int(modulus),
                bool(emit_phase_vectors),
                bool(profile),
                action_storage=str(action_storage),
                threads=threads,
            )
            if str(payload.get("status", "")).lower() != "ok":
                raise RuntimeError(str(payload.get("message", "_css_logical_diag_native returned non-ok status")))
            payload["backend_impl"] = "css_logical_diag"
            payload.setdefault("binding_transport", "nanobind")
            out = dict(payload)
            if str(out.get("logical_action_representation", "")) == "parity_phase_v1":
                out["parity_actions"] = _parity_phase_strings(lz_arr, lx_arr, int(modulus))
            return out
        except (ImportError, OSError, AttributeError):
            pass

    exe = _css_logical_runtime_path("css_logical_diag")
    with tempfile.TemporaryDirectory(prefix="css_logical_diag_", dir=tmp_dir) as td:
        lz_path = os.path.join(td, "lz.imat")
        lx_path = os.path.join(td, "lx.bmat")
        _write_int_matrix_native(lz_path, lz_arr)
        _write_binary_matrix_native(lx_path, lx_arr)
        cmd = [
            exe,
            "--lz",
            lz_path,
            "--lx",
            lx_path,
            "--n",
            str(int(modulus)),
            "--action-storage",
            str(action_storage),
            "--threads",
            str(int(threads)),
            "--quiet",
        ]
        if bool(profile):
            cmd.append("--profile")
        if not bool(emit_phase_vectors):
            cmd.append("--skip-phase-vectors")
        payload = _run_json_cmd(cmd)
        payload["backend_impl"] = "css_logical_diag"
        payload.setdefault("binding_transport", "subprocess")
        out = dict(payload)
        if str(out.get("logical_action_representation", "")) == "parity_phase_v1":
            out["parity_actions"] = _parity_phase_strings(lz_arr, lx_arr, int(modulus))
        return out


def _comm_method_native_payload(
    sx,
    lx,
    sz,
    level: int,
    *,
    profile: bool = False,
    threads: int = 0,
    action_storage: str = "auto",
    tmp_dir: str | None = None,
) -> dict[str, object]:
    """Run the native CSS-logical commutator helper; the helper's input files go under `tmp_dir`.

    `threads` is validated as for `_diag_actions_native_payload`.
    """
    threads = _resolve_forwarded_threads(threads)
    sx_arr = np.ascontiguousarray((np.asarray(sx, dtype=np.int8) & 1).astype(np.int8, copy=False))
    lx_arr = np.ascontiguousarray((np.asarray(lx, dtype=np.int8) & 1).astype(np.int8, copy=False))
    sz_arr = None
    if sz is not None:
        sz_arr = (np.asarray(sz, dtype=np.int8) & 1).astype(np.int8, copy=False)
        if sz_arr.ndim == 1 and sz_arr.size == 0:
            sz_arr = np.zeros((0, sx_arr.shape[1] if sx_arr.ndim == 2 else 0), dtype=np.int8)
        elif sz_arr.ndim == 1:
            sz_arr = sz_arr.reshape(1, -1)
        if sz_arr.ndim != 2:
            raise ValueError("SZ must be a 2D binary matrix")
        sz_arr = np.ascontiguousarray(sz_arr, dtype=np.int8)

    physical_width = max(int(arr.shape[-1]) for arr in (sx_arr, lx_arr, sz_arr) if arr is not None)
    # The in-process kernel cannot stop mid-run: under a deadline it is the killable helper.
    if _css_logical_comm_extension_available() and remaining_sec() is None:
        try:
            module = _css_logical_comm_native()
            controls = {"threads": int(threads), "action_storage": str(action_storage)}
            sz_native = np.zeros((0, physical_width), dtype=np.int8) if sz_arr is None else sz_arr
            payload = module.run_comm(sx_arr, lx_arr, sz_native, int(level), bool(profile), **controls)
            if str(payload.get("status", "")).lower() != "ok":
                raise RuntimeError(str(payload.get("message", "_css_logical_comm_native returned non-ok status")))
            payload["backend_impl"] = "css_logical_comm"
            payload.setdefault("binding_transport", "nanobind")
            return dict(payload)
        except (ImportError, OSError, AttributeError):
            pass

    exe = _css_logical_runtime_path("css_logical_comm")
    with tempfile.TemporaryDirectory(prefix="css_logical_comm_", dir=tmp_dir) as td:
        sx_path = os.path.join(td, "sx.bmat")
        lx_path = os.path.join(td, "lx.bmat")
        _write_binary_matrix_native(sx_path, sx_arr)
        _write_binary_matrix_native(lx_path, lx_arr)
        cmd = [
            exe,
            "--sx",
            sx_path,
            "--lx",
            lx_path,
            "--t",
            str(int(level)),
            "--qubits",
            str(physical_width),
            "--threads",
            str(int(threads)),
            "--action-storage",
            str(action_storage),
            "--quiet",
        ]
        if bool(profile):
            cmd.append("--profile")
        if sz_arr is not None:
            sz_path = os.path.join(td, "sz.bmat")
            _write_binary_matrix_native(sz_path, sz_arr)
            cmd.extend(["--sz", sz_path])
        payload = _run_json_cmd(cmd)
        payload["backend_impl"] = "css_logical_comm"
        payload.setdefault("binding_transport", "subprocess")
        return dict(payload)


def _module_extension_indices(rows, seed, modulus: int) -> list[int]:
    """Return exact module-extension row indices from the in-process CSS-logical extension."""
    rows_arr = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
    seed_arr = np.ascontiguousarray(np.asarray(seed, dtype=np.int64))
    if rows_arr.ndim != 2 or seed_arr.ndim != 2:
        raise ValueError("module rows and seed must be 2D integer matrices")
    if rows_arr.shape[1] != seed_arr.shape[1]:
        raise ValueError("module rows and seed must have the same width")
    module = _css_logical_comm_native()
    if module is None:
        raise ImportError(f"autkit._css_logical_comm_native is not built; {_binding_runtime.NATIVE_REBUILD_HINT}")
    return [int(i) for i in module._module_extension_indices(rows_arr, seed_arr, int(modulus))]


def _howell_form(rows, modulus: int, *, pivot_cols: int | None = None, r0: int = 0) -> np.ndarray:
    """Return the Howell form of `rows` modulo the power of two `modulus`.

    Pivots are taken in the first `pivot_cols` columns (default: all) and only
    below the first `r0` rows, which stay as a reduced prefix. Zero rows below
    the prefix are dropped. Modulus 2 uses binary reduced row echelon form.
    """
    arr = np.asarray(rows, dtype=np.int64)
    if arr.ndim != 2:
        raise ValueError("Howell input must be a 2D integer matrix")
    width = int(arr.shape[1])
    pivots = width if pivot_cols is None else min(int(pivot_cols), width)
    if int(modulus) == 2:
        from .._linalg.gf2_rref import gf2_reduce

        if arr.shape[0] == 0:
            return np.zeros((0, width), dtype=np.int64)
        work, _, _ = gf2_reduce(arr & 1, columns=pivots, start_row=min(int(r0), int(arr.shape[0])))
        keep = work.any(axis=1)
        keep[: int(r0)] = True
        return work[keep].astype(np.int64)
    module = _css_logical_comm_native()
    if module is None:
        raise ImportError(f"autkit._css_logical_comm_native is not built; {_binding_runtime.NATIVE_REBUILD_HINT}")
    reduced = module._howell_form(np.ascontiguousarray(arr), int(modulus), pivots, int(r0))
    return np.asarray(reduced, dtype=np.int64).reshape(len(reduced), width)


def _howell_residue(A, B, modulus: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(R, V)` with `B = R + V @ A (mod modulus)` and `R` reduced by the span of `A`.

    `B` may be one row; `R` then has the same shape.
    """
    a = np.atleast_2d(np.asarray(A, dtype=np.int64))
    b_in = np.asarray(B, dtype=np.int64)
    b = np.atleast_2d(b_in)
    m, n = a.shape
    r = int(b.shape[0])
    if int(b.shape[1]) != n:
        raise ValueError(f"_howell_residue: A has {n} columns, B has {b.shape[1]}")
    stacked = np.block([[b, np.zeros((r, m), dtype=np.int64)], [a, np.eye(m, dtype=np.int64)]])
    reduced = _howell_form(stacked, modulus, pivot_cols=n, r0=r)
    residual = reduced[:r, :n]
    coefficients = np.mod(-reduced[:r, n:], int(modulus))
    return (residual[0] if b_in.ndim == 1 else residual), coefficients


def _bin_indices(row) -> list[int]:
    """Return nonzero indices in one binary row."""
    return [int(i) for i in np.flatnonzero(np.asarray(row).reshape(-1)).tolist()]


_PHASE_SYMBOLS: dict[int, str] = {
    1: "I",
    2: "Z",
    4: "S",
    8: "T",
    16: "T^(1/2)",
    32: "T^(1/4)",
    64: "T^(1/8)",
    128: "T^(1/16)",
}


def _phase_symbol(den: int) -> str:
    """Return the phase symbol for denominator `den`, or an RZ_PI_k fallback."""
    d = int(den)
    return _PHASE_SYMBOLS.get(d, f"RZ_PI_{d // 2 if d > 1 else 1}")


def _format_phase_symbol(den: int, mult: int = 1) -> str:
    """Return the phase symbol for `mult / den` without digit concatenation on RZ_PI_k."""
    label = _phase_symbol(den)
    m = int(mult)
    if m == 1:
        return label
    if label.startswith("RZ_PI_"):
        return f"{label}^{m}"
    return f"{label}{m}"


def _z2str(z, modulus: int) -> str:
    """Format one native physical Z vector in the compact phase-gate syntax."""
    # Python integers: at level 62 the doubled modulus leaves the int64 range.
    values = [int(x) for x in np.asarray(z).reshape(-1).tolist()]
    m = int(modulus)
    parts = [(m // math.gcd(x, m), x // math.gcd(x, m), i) for i, x in enumerate(values) if x > 0]
    out = ""
    last = ""
    for d, mult, idx in sorted(parts):
        next_sym = f" {_format_phase_symbol(d, mult)}"
        if next_sym != last:
            last = next_sym
            out += next_sym
        out += f"[{idx}]"
    return out if out else " I"


def _cp2str(q_vec, v_rows, modulus: int) -> str:
    """Format one native logical CP vector in the compact phase-gate syntax."""
    # Python integers: at level 62 the doubled modulus 2^63 leaves the int64 range.
    q = [int(x) for x in np.asarray(q_vec).reshape(-1).tolist()]
    v = np.asarray(v_rows, dtype=np.int8)
    if v.ndim == 1:
        v = v.reshape(1, -1)
    if not q or v.size == 0:
        return " I"
    doubled = 2 * int(modulus)
    logical_width = int(v.shape[1])
    items = []
    for i, value in enumerate(q):
        if value <= 0:
            continue
        divisor = math.gcd(value, doubled)
        row = tuple(int(x) for x in v[i].tolist())
        items.append((logical_width - sum(row), doubled // divisor, value // divisor, row))
    if not items:
        return " I"
    out = ""
    phase = ""
    last = ""
    for _, d, mult, row in reversed(sorted(items)):
        weight = int(sum(row))
        if weight == 0:
            phase = f"w{mult}/{d}" if int(d) > 1 else ""
            continue
        next_sym = f" {'C' * max(0, weight - 1)}{_format_phase_symbol(d, mult)}"
        if next_sym != last:
            last = next_sym
            out += next_sym
        out += str(_bin_indices(row)).replace(" ", "")
    return phase + (out if out else " I")


def _phase_coefficient_label(value: int, modulus: int) -> str:
    """Return the phase label for `exp(2*pi*i*value/modulus)`."""
    coefficient = int(value) % int(modulus)
    if coefficient == 0:
        return "I"
    divisor = math.gcd(coefficient, int(modulus))
    denominator = int(modulus) // divisor
    numerator = coefficient // divisor
    return _format_phase_symbol(denominator, numerator)


def _parity_phase_strings(k_l, lx, modulus: int) -> list[str]:
    """Format exact logical actions without expanding their ANF orbit.

    A physical diagonal row `z` acts on logical bits `x` with phase
    `sum_j z[j] * parity(LX[:, j] & x)` modulo `modulus`.  Combining
    columns with the same logical support yields at most `n` exact parity
    terms per generator. `modulus` is a power of two. A row whose entries
    are all `0` or `modulus / 2` acts as a logical Pauli, found from one
    GF(2) product; the other rows are combined by the native extension.
    """
    z_rows = np.asarray(k_l, dtype=np.int64)
    lx_arr = (np.asarray(lx, dtype=np.int8) & 1).astype(np.int8, copy=False)
    if z_rows.size == 0:
        return []
    if z_rows.ndim == 1:
        z_rows = z_rows.reshape(1, -1)
    if lx_arr.ndim != 2 or z_rows.shape[1] != lx_arr.shape[1]:
        raise ValueError("K_L and LX must have the same physical width")
    m = int(modulus)
    pauli_scale = m // 2
    reduced = z_rows % m
    is_pauli = np.all((reduced == 0) | (reduced == pauli_scale), axis=1)
    actions: list[str | None] = [None] * int(z_rows.shape[0])
    pauli_rows = np.flatnonzero(is_pauli)
    if pauli_rows.size:
        # Pauli coefficients are `pauli_scale * parity` modulo the power of two `m`.
        if pauli_scale == 0:
            parities = np.zeros((int(pauli_rows.size), int(lx_arr.shape[0])), dtype=np.uint8)
        else:
            bits = np.ascontiguousarray((reduced[pauli_rows] == pauli_scale).astype(np.uint8).T)
            parities = gf2_matmul(lx_arr.view(np.uint8), bits).T
        label = _phase_coefficient_label(pauli_scale, m)
        for row, bits in zip(pauli_rows.tolist(), parities, strict=True):
            qubits = np.flatnonzero(bits).tolist()
            actions[row] = label + "".join(f"[{q}]" for q in qubits) if qubits and pauli_scale else "I"
    general_rows = np.flatnonzero(~is_pauli)
    if general_rows.size:
        module = _css_logical_diag_native()
        if module is None:
            supports = [tuple(np.flatnonzero(column).tolist()) for column in lx_arr.T]
            for row in general_rows.tolist():
                combined: dict[tuple[int, ...], int] = {}
                for support, coefficient in zip(supports, reduced[row].tolist(), strict=True):
                    if support and coefficient:
                        combined[support] = (combined.get(support, 0) + int(coefficient)) % m
                grouped_fallback: dict[str, list[str]] = {}
                for support, coefficient in sorted(combined.items(), key=lambda item: (len(item[0]), item[0])):
                    if coefficient:
                        phase = _phase_coefficient_label(coefficient, m)
                        grouped_fallback.setdefault(phase, []).append("[" + ",".join(map(str, support)) + "]")
                parts = [f"PARITY_{phase}{''.join(groups)}" for phase, groups in grouped_fallback.items()]
                actions[row] = " ".join(parts) if parts else "I"
            return [str(action) for action in actions]
        support_offsets, support_text, row_offsets, term_group, term_coefficient = module._parity_terms(
            np.ascontiguousarray(reduced[general_rows]), np.ascontiguousarray(lx_arr), m
        )
        text = support_text.decode("ascii")
        offsets = support_offsets.tolist()
        labels: dict[int, str] = {}
        for position, row in enumerate(general_rows.tolist()):
            start, stop = int(row_offsets[position]), int(row_offsets[position + 1])
            grouped: dict[str, list[str]] = {}
            terms = zip(term_group[start:stop].tolist(), term_coefficient[start:stop].tolist(), strict=True)
            for group, coefficient in terms:
                coefficient_label = labels.get(coefficient)
                if coefficient_label is None:
                    coefficient_label = labels[coefficient] = _phase_coefficient_label(coefficient, m)
                grouped.setdefault(coefficient_label, []).append(text[offsets[group] : offsets[group + 1]])
            parts = [f"PARITY_{label}{''.join(groups)}" for label, groups in grouped.items()]
            actions[row] = " ".join(parts) if parts else "I"
    return [str(action) for action in actions]


def DiagLOActionsData(lz, lx, modulus, profile: bool = False, tmp_dir: str | None = None, *, threads: int = 0):
    """Return exact diagonal-action data in dense or factorized parity form.

    Small logical orbits return dense arrays. Large logical orbits return empty
    dense arrays plus `parity_actions`, which avoids allocating the full
    ANF truth table. `threads` sets the native OpenMP thread count (`0` keeps
    the runtime default). A helper run writes its input files under `tmp_dir`
    (`None`: the system temporary directory).
    """
    lz_arr = np.asarray(lz, dtype=np.int64)
    lx_arr = coerce_binary_matrix(lx)
    if lz_arr.ndim == 1 and lz_arr.size == 0:
        lz_arr = np.zeros((0, lx_arr.shape[1] if lx_arr.ndim == 2 else 0), dtype=np.int64)
    elif lz_arr.ndim == 1:
        lz_arr = lz_arr.reshape(1, -1)
    if lx_arr.ndim == 1 and lx_arr.size == 0:
        lx_arr = np.zeros((0, 0), dtype=np.int8)
    elif lx_arr.ndim == 1:
        lx_arr = lx_arr.reshape(1, -1)
    profile_enabled = bool(profile)
    payload = _diag_actions_native_payload(
        lz_arr,
        lx_arr,
        int(modulus),
        profile=profile_enabled,
        threads=threads,
        tmp_dir=tmp_dir,
    )
    v_list = _coerce_int_matrix(payload.get("v_list", []), width=lx_arr.shape[0], dtype=np.int8)
    phase_vectors = _coerce_int_matrix(payload.get("phase_vectors", []), width=v_list.shape[0], dtype=np.int64)
    cp_vectors = _coerce_int_matrix(payload.get("cp_vectors", []), width=v_list.shape[0], dtype=np.int64)
    representation = str(payload.get("logical_action_representation", "dense_cp_v1"))
    raw_parity_actions = payload.get("parity_actions", [])
    if not isinstance(raw_parity_actions, (list, tuple)):
        raise RuntimeError("CSS-logical diagonal helper returned malformed parity actions")
    return {
        "phase_vectors": phase_vectors,
        "v_list": v_list,
        "cp_vectors": cp_vectors,
        "parity_actions": [str(action) for action in raw_parity_actions],
        "logical_action_representation": representation,
        "materialized_logical_orbit": bool(payload.get("materialized_logical_orbit", representation == "dense_cp_v1")),
        "backend_impl": str(payload.get("backend_impl", "css_logical_diag")),
        "native_profile": (
            {
                "orbit_count": _payload_int(payload, "orbit_count", int(v_list.shape[0])),
                "logical_action_representation": representation,
                "materialized_logical_orbit": bool(
                    payload.get("materialized_logical_orbit", representation == "dense_cp_v1")
                ),
                "orbit_sec": _payload_float(payload, "orbit_sec", 0.0),
                "phase_sec": _payload_float(payload, "phase_sec", 0.0),
                "cp_sec": _payload_float(payload, "cp_sec", 0.0),
                "total_sec": _payload_float(payload, "total_sec", 0.0),
                "omp_threads": _payload_int(payload, "omp_threads", 1),
                "binding_transport": str(payload.get("binding_transport", "subprocess")),
            }
            if profile_enabled
            else {}
        ),
    }


def CommMethodData(
    sx,
    lx,
    sz,
    t,
    compact=True,
    profile: bool = False,
    threads: int = 0,
    action_storage: str = "auto",
    tmp_dir: str | None = None,
    *,
    strings: bool = True,
):
    """Return exact native commutator data with automatic bounded storage.

    `threads` sets the native OpenMP thread count (`0` keeps the runtime
    default). `action_storage` is `"auto"` (default), `"dense"` or
    `"compact"`; the forced modes exist for exactness cross-checks. A helper
    run writes its input files under `tmp_dir` (`None`: the system temporary
    directory). `strings=False` leaves `z_strings` and `logical_actions`
    empty, for callers that only read the matrices.
    """
    sx_arr = coerce_binary_matrix(sx)
    lx_arr = coerce_binary_matrix(lx)
    sz_arr = None if sz is None else coerce_binary_matrix(sz)
    if sx_arr.ndim == 1 and sx_arr.size == 0:
        sx_arr = np.zeros((0, lx_arr.shape[1] if lx_arr.ndim == 2 else 0), dtype=np.int8)
    elif sx_arr.ndim == 1:
        sx_arr = sx_arr.reshape(1, -1)
    if lx_arr.ndim == 1 and lx_arr.size == 0:
        lx_arr = np.zeros((0, sx_arr.shape[1] if sx_arr.ndim == 2 else 0), dtype=np.int8)
    elif lx_arr.ndim == 1:
        lx_arr = lx_arr.reshape(1, -1)
    profile_enabled = bool(profile)
    payload = _comm_method_native_payload(
        sx_arr,
        lx_arr,
        sz_arr,
        int(t),
        profile=profile_enabled,
        threads=threads,
        action_storage=str(action_storage),
        tmp_dir=tmp_dir,
    )
    n = max(int(sx_arr.shape[1]), int(lx_arr.shape[1]))
    modulus = 1 << int(t)
    v_rows = _coerce_int_matrix(payload.get("v_list", []), width=lx_arr.shape[0], dtype=np.int8)
    q_rows = _coerce_int_matrix(payload.get("q_list", []), width=v_rows.shape[0], dtype=np.int64)
    k_l = _coerce_int_matrix(payload.get("k_l", []), width=n, dtype=np.int64)
    k_m = _coerce_int_matrix(payload.get("k_m", []), width=n, dtype=np.int64)
    representation = str(payload.get("logical_action_representation", "dense_cp_v1"))
    if not strings:
        z_strings, logical_actions = [], []
    elif representation == "parity_phase_v1":
        z_strings = [_z2str(row, modulus) for row in k_l]
        logical_actions = _parity_phase_strings(k_l, lx_arr, modulus)
    elif bool(compact):
        z_strings = [_z2str(row, modulus) for row in k_l]
        logical_actions = [_cp2str(2 * row, v_rows, modulus) for row in q_rows]
    else:
        z_strings = [" ".join(str(int(x)) for x in row.tolist()) for row in k_l]
        logical_actions = [" ".join(str(int(x)) for x in row.tolist()) for row in q_rows]
    native_profile = (
        {
            "km_strategy": str(payload.get("km_strategy", "")),
            "km_sec": _payload_float(payload, "km_sec", 0.0),
            "comm_z_sec": _payload_float(payload, "comm_z_sec", 0.0),
            "diag_action_sec": _payload_float(payload, "diag_action_sec", 0.0),
            "reduce_sec": _payload_float(payload, "reduce_sec", 0.0),
            "total_sec": _payload_float(payload, "total_sec", 0.0),
            "orbit_rows": _payload_int(payload, "orbit_rows", 0),
            "comm_spaces": _payload_int(payload, "comm_spaces", int(sx_arr.shape[0])),
            "logical_orbit": _payload_int(payload, "logical_orbit", int(v_rows.shape[0])),
            "km_constraint_rows": _payload_int(payload, "km_constraint_rows", 0),
            "logical_action_representation": representation,
            "materialized_logical_orbit": bool(
                payload.get("materialized_logical_orbit", representation == "dense_cp_v1")
            ),
            "omp_threads": _payload_int(payload, "omp_threads", 1),
            "binding_transport": str(payload.get("binding_transport", "subprocess")),
        }
        if profile_enabled
        else {}
    )
    return {
        "K_L": k_l,
        "q_list": q_rows,
        "V": v_rows,
        "K_M": k_m,
        "z_strings": z_strings,
        "logical_actions": logical_actions,
        "diag_action_backend": str(payload.get("backend_impl", "css_logical_comm")),
        "diag_action_profile": native_profile,
        "backend_impl": str(payload.get("backend_impl", "css_logical_comm")),
        "backend_profile": native_profile,
        "logical_action_representation": representation,
        "materialized_logical_orbit": bool(payload.get("materialized_logical_orbit", representation == "dense_cp_v1")),
        "level": int(t),
    }


def format_transversal_diagonal_report(z_generators, logical_actions) -> str:
    """Format paired physical/logical diagonal generators as report text."""
    lines: list[str] = []
    for i, (z_gen, action) in enumerate(zip(list(z_generators), list(logical_actions), strict=True)):
        lines.append(f"Generator {int(i)}")
        lines.append(f"Z generator: {str(z_gen).strip()}")
        lines.append(f"Logical action: {str(action).strip()}")
        lines.append("")
    return "\n".join(lines).rstrip() + ("\n" if lines else "")


_ACTION_RE = re.compile(r"(?P<gate>[A-Z0-9^()/_]+)(?P<groups>(?:\[[0-9,]+\])*)")
_PARITY_ACTION_RE = re.compile(
    r"PARITY_(?P<gate>RZ_PI_[0-9]+(?:\^[0-9]+)?|T\^\(1/[0-9]+\)[0-9]*|[A-Z]+[0-9]*)"
    r"(?P<groups>(?:\[[0-9,]+\])*)"
)


def diagonal_action_to_gate_tuples(action: str):
    """Parse compact logical diagonal-action text into stable gate tuples."""
    out = []
    text = str(action).strip()
    for match in _PARITY_ACTION_RE.finditer(text):
        gate = f"PARITY_{match.group('gate')}"
        groups = re.findall(r"\[([0-9,]+)\]", match.group("groups"))
        for group in groups:
            qubits = tuple(int(tok) for tok in group.split(",") if tok.strip())
            out.append(tuple([gate] + list(qubits)))
    text = _PARITY_ACTION_RE.sub(" ", text)
    for match in _ACTION_RE.finditer(text):
        gate = match.group("gate")
        groups = re.findall(r"\[([0-9,]+)\]", match.group("groups"))
        if not gate or not groups:
            continue
        qubits = tuple(int(tok) for group in groups for tok in group.split(",") if tok.strip())
        out.append(tuple([gate] + list(qubits)))
    return out


# Compact CP phase text (`S[0][3] S3[1][2]`, `CZ[0,1]`, `PARITY_S[0,1]`, `w1/4`) lowered to gate operations.

_DEFAULT_CP_ACTION_MAX_EXPANDED_OPS = 250_000


_CSS_LOGICAL_PARITY_RE = re.compile(
    r"PARITY_(?P<label>RZ_PI_[0-9]+(?:\^[0-9]+)?|T\^\(1/[0-9]+\)[0-9]*|[A-Z]+[0-9]*)"
    r"(?P<groups>(?:\[[0-9,]+\])*)"
)


_COMPACT_CP_GROUP_PATTERN = r"\[[0-9]+(?:,[0-9]+)*\]"


_COMPACT_CP_LABEL_PATTERN = r"C*(?:RZ_PI_[0-9]+(?:\^[0-9]+)?|T\^\(1/[0-9]+\)[0-9]*|[A-Z]+[0-9]*)"


_COMPACT_CP_TERM_TOKEN_RE = re.compile(
    rf"(?P<parity>PARITY_)?(?P<label>{_COMPACT_CP_LABEL_PATTERN})"
    rf"(?P<groups>(?:{_COMPACT_CP_GROUP_PATTERN})+)"
)


_COMPACT_CP_GLOBAL_TOKEN_RE = re.compile(r"w(?P<numerator>[0-9]+)(?:/(?P<denominator>[0-9]+))?")


def _cp_symbol_angle(symbol: str) -> float | None:
    """Resolve a compact CSS-logical phase symbol to an angle."""
    sym = str(symbol)
    if sym == "Z":
        return math.pi
    if sym == "S":
        return math.pi / 2.0
    if sym == "T":
        return math.pi / 4.0
    match = re.match(r"^T\^\(1/([0-9]+)\)$", sym)
    if match is not None:
        den = int(match.group(1))
        if den > 0:
            return math.pi / (4.0 * den)
    match = re.match(r"^RZ_PI_([0-9]+)$", sym)
    if match is not None and int(match.group(1)) > 0:
        return math.pi / float(match.group(1))
    return None


def _split_phase_label(label: str) -> tuple[str, int, int]:
    """Return `(base_symbol, multiplier, control_count)` for a CSS-logical phase label."""
    text = str(label).strip()
    controls = len(text) - len(text.lstrip("C"))
    base = text[controls:]
    match = re.match(r"^(?P<sym>T\^\(1/[0-9]+\))(?P<mult>[0-9]*)$", base)
    if match is not None:
        return match.group("sym"), int(match.group("mult") or "1"), controls
    match = re.match(r"^(?P<sym>RZ_PI_[0-9]+)(?:\^(?P<mult>[0-9]+))?$", base)
    if match is not None:
        return match.group("sym"), int(match.group("mult") or "1"), controls
    if base.startswith("RZ_PI_"):
        return base, 1, controls
    match = re.match(r"^(?P<sym>[A-Z]+)(?P<mult>[0-9]*)$", base)
    if match is None:
        return base, 1, controls
    return match.group("sym"), int(match.group("mult") or "1"), controls


_ZERO_ANGLE_EPS = 1e-30


def _normalize_phase_angle(angle: float) -> float:
    """Normalize an angle modulo 2*pi."""
    period = 2.0 * math.pi
    value = math.fmod(float(angle), period)
    if value < 0:
        value += period
    if abs(value - period) < _ZERO_ANGLE_EPS or abs(value - period) < 1e-12:
        value = 0.0
    return float(value)


def _parity_phase_ops(qubits: Sequence[int], angle: float) -> list[tuple[object, ...]]:
    """Lower an arbitrary multi-qubit phase using parity phases and CNOT ladders."""
    qs = [int(q) for q in list(qubits)]
    if not qs:
        return []
    if len(set(qs)) != len(qs):
        raise ValueError(f"controlled-phase term has repeated qubits: {qs}")
    predicted_ops = (len(qs) - 1) * (1 << len(qs)) + 1
    if predicted_ops > _DEFAULT_CP_ACTION_MAX_EXPANDED_OPS:
        raise ValueError(
            "controlled-phase lowering requires "
            f"{predicted_ops} expanded operations for arity {len(qs)}; "
            f"the safety limit is {_DEFAULT_CP_ACTION_MAX_EXPANDED_OPS}"
        )
    ops: list[tuple[object, ...]] = []
    denom = float(1 << (len(qs) - 1))
    for mask in range(1, 1 << len(qs)):
        subset = [qs[i] for i in range(len(qs)) if (mask >> i) & 1]
        sign = 1.0 if (len(subset) % 2) == 1 else -1.0
        coeff = sign * float(angle) / denom
        if len(subset) == 1:
            ops.append(("u1", float(coeff), int(subset[0])))
            continue
        target_q = int(subset[-1])
        controls_q = [int(q) for q in subset[:-1]]
        ops.extend(("cx", int(ctrl), target_q) for ctrl in controls_q)
        ops.append(("u1", float(coeff), target_q))
        ops.extend(("cx", int(ctrl), target_q) for ctrl in reversed(controls_q))
    return ops


def _phase_to_ops(controls: list[int], target: int, angle: float) -> list[tuple[object, ...]]:
    """Map one phase term to supported QASM gate ops."""
    eps = 1e-10
    angle = _normalize_phase_angle(float(angle))
    if abs(angle) < _ZERO_ANGLE_EPS:
        return []
    if len(controls) == 0:
        if abs(angle - math.pi) < eps:
            return [("z", int(target))]
        if abs(angle - (math.pi / 2.0)) < eps:
            return [("s", int(target))]
        if abs(angle - (3.0 * math.pi / 2.0)) < eps:
            return [("sdg", int(target))]
        if abs(angle - (math.pi / 4.0)) < eps:
            return [("t", int(target))]
        if abs(angle - (7.0 * math.pi / 4.0)) < eps:
            return [("tdg", int(target))]
        return [("u1", float(angle), int(target))]
    if len(controls) == 1:
        c = int(controls[0])
        if abs(angle - math.pi) < eps:
            return [("cz", c, int(target))]
        return [("cu1", float(angle), c, int(target))]
    return _parity_phase_ops([int(x) for x in list(controls)] + [int(target)], float(angle))


def _validate_compact_cp_action_syntax(action: object) -> None:
    """Require the complete compact CP string to match the grammar."""
    text = str(action).strip()
    if not text:
        return
    global_tokens = 0
    identity_tokens = 0
    phase_tokens = 0
    for token in text.split():
        global_match = _COMPACT_CP_GLOBAL_TOKEN_RE.fullmatch(token)
        if global_match is not None:
            global_tokens += 1
            denominator = int(global_match.group("denominator") or "1")
            if denominator <= 0:
                raise ValueError(f"compact CP global phase has a zero denominator: {token!r}")
            if global_tokens > 1:
                raise ValueError("compact CP action contains more than one global-phase token")
            continue
        if token == "I":
            identity_tokens += 1
            if identity_tokens > 1:
                raise ValueError("compact CP action contains more than one identity token")
            continue
        term_match = _COMPACT_CP_TERM_TOKEN_RE.fullmatch(token)
        if term_match is None:
            raise ValueError(f"unsupported or malformed compact CP token: {token!r}")
        phase_tokens += 1
        label = str(term_match.group("label"))
        base, _multiplier, declared_controls = _split_phase_label(label)
        if term_match.group("parity") and declared_controls:
            raise ValueError(f"parity-phase label cannot declare controls: {label!r}")
        if base.startswith("T^(1/"):
            denominator_match = re.fullmatch(r"T\^\(1/([0-9]+)\)", base)
            if denominator_match is None or int(denominator_match.group(1)) <= 0:
                raise ValueError(f"compact CP phase label has a zero denominator: {label!r}")
        if base.startswith("RZ_PI_"):
            denominator_match = re.fullmatch(r"RZ_PI_([0-9]+)", base)
            if denominator_match is None or int(denominator_match.group(1)) <= 0:
                raise ValueError(f"compact CP phase label has a zero denominator: {label!r}")
        if _cp_symbol_angle(base) is None:
            raise ValueError(f"unsupported compact CP phase label: {label!r}")
    if identity_tokens and phase_tokens:
        raise ValueError("compact CP identity token cannot be combined with phase terms")


def _xor_phase_to_ops(qubits: Sequence[int], angle: float) -> list[tuple[object, ...]]:
    """Lower `exp(i*angle*parity(qubits))` with a CNOT ladder."""
    support = [int(q) for q in qubits]
    if not support:
        return []
    if len(set(support)) != len(support):
        raise ValueError(f"parity-phase term has repeated qubits: {support}")
    if len(support) == 1:
        return _phase_to_ops([], support[0], float(angle))
    target = support[-1]
    controls = support[:-1]
    ops: list[tuple[object, ...]] = [("cx", control, target) for control in controls]
    ops.extend(_phase_to_ops([], target, float(angle)))
    ops.extend(("cx", control, target) for control in reversed(controls))
    return ops


def _css_logical_parity_terms(text: str) -> list[tuple[list[int], float, str]]:
    """Parse exact factorized logical parity phases."""
    terms: list[tuple[list[int], float, str]] = []
    for match in _CSS_LOGICAL_PARITY_RE.finditer(str(text).strip()):
        base, mult, _controls = _split_phase_label(match.group("label"))
        base_angle = _cp_symbol_angle(base)
        if base_angle is None:
            continue
        for raw in re.findall(r"\[([0-9,]+)\]", match.group("groups")):
            support = [int(x) for x in raw.split(",") if x.strip()]
            if support:
                if len(set(support)) != len(support):
                    raise ValueError(f"parity-phase term has repeated qubits: {support}")
                terms.append((support, float(mult) * float(base_angle), str(match.group("label"))))
    return terms


def _phase_term_groups(label: str, groups: str, controls: int) -> list[list[int]]:
    """The qubit groups of one compact phase term such as `CZ[0,1][2,3]`.

    Each group lists `controls + 1` distinct qubits: the declared controls
    and the target.

    Raises:
        ValueError: A group has another arity or repeats a qubit.
    """
    out: list[list[int]] = []
    for raw in re.findall(r"\[([0-9,]+)\]", groups):
        indices = [int(x) for x in raw.split(",") if x.strip()]
        if not indices:
            continue
        if len(indices) != int(controls) + 1:
            raise ValueError(
                f"phase term {label!r} declares {controls} controls "
                f"but group {indices} has arity {len(indices)}; expected {int(controls) + 1}"
            )
        if len(set(indices)) != len(indices):
            raise ValueError(f"controlled-phase term has repeated qubits: {indices}")
        out.append(indices)
    return out


def _css_logical_phase_terms(text: str) -> list[tuple[list[int], int, float]]:
    """Parse compact CSS-logical phase text into `(controls, target, angle)` terms."""
    terms: list[tuple[list[int], int, float]] = []
    text = _CSS_LOGICAL_PARITY_RE.sub(" ", str(text))
    pattern = re.compile(
        r"(?P<label>C*(?:RZ_PI_[0-9]+(?:\^[0-9]+)?|T\^\(1/[0-9]+\)[0-9]*|[A-Z]+[0-9]*))"
        r"(?P<groups>(?:\[[0-9,]+\])*)"
    )
    for match in pattern.finditer(str(text).strip()):
        base, mult, declared_controls = _split_phase_label(match.group("label"))
        base_angle = _cp_symbol_angle(base)
        if base_angle is None:
            continue
        angle = float(mult) * float(base_angle)
        groups = _phase_term_groups(match.group("label"), match.group("groups"), declared_controls)
        terms.extend((indices[:-1], indices[-1], angle) for indices in groups)
    return terms


def _cp_action_expanded_op_count(
    parity_terms: Sequence[tuple[list[int], float, str]],
    phase_terms: Sequence[tuple[list[int], int, float]],
) -> int:
    """Return the exact operation count produced by the lowering."""
    count = 0
    for support, angle, _label in parity_terms:
        arity = int(len(support))
        if arity <= 0:
            continue
        phase_ops = int(abs(_normalize_phase_angle(float(angle))) >= _ZERO_ANGLE_EPS)
        count += phase_ops if arity == 1 else 2 * (arity - 1) + phase_ops
    for controls, _target, angle in phase_terms:
        if abs(_normalize_phase_angle(float(angle))) < _ZERO_ANGLE_EPS:
            continue
        arity = int(len(controls)) + 1
        count += 1 if arity <= 2 else (arity - 1) * (1 << arity) + 1
    return int(count)


def _validate_cp_term_bounds(
    parity_terms: Sequence[tuple[list[int], float, str]],
    phase_terms: Sequence[tuple[list[int], int, float]],
    *,
    n_qubits: object,
) -> None:
    """Require every parsed compact-action index to name a logical qubit."""
    if isinstance(n_qubits, (bool, np.bool_)) or not isinstance(n_qubits, (int, np.integer)):
        raise ValueError("n_qubits must be a non-negative integer")
    n = int(n_qubits)
    if n < 0:
        raise ValueError("n_qubits must be a non-negative integer")
    for support, _angle, label in parity_terms:
        invalid = [int(index) for index in support if int(index) < 0 or int(index) >= n]
        if invalid:
            raise ValueError(f"parity-phase term {label!r} has qubits outside range(0, {n}): {invalid}")
    for controls, target, _angle in phase_terms:
        indices = [*controls, target]
        invalid = [int(index) for index in indices if int(index) < 0 or int(index) >= n]
        if invalid:
            raise ValueError(f"controlled-phase term has qubits outside range(0, {n}): {invalid}")


def cp_action_to_ops(action: str, *, n_qubits: int | None = None) -> tuple[float, list[tuple[object, ...]]]:
    """Convert compact logical CP action text to executable gate ops."""
    _validate_compact_cp_action_syntax(action)
    global_phase = 0.0
    phase_match = re.search(r"\bw([0-9]+)(?:/([0-9]+))?", str(action))
    if phase_match is not None:
        num = int(phase_match.group(1))
        den = int(phase_match.group(2) or "1")
        if den:
            global_phase = 2.0 * math.pi * (float(num) / float(den))
    parity_terms = _css_logical_parity_terms(action)
    phase_terms = _css_logical_phase_terms(action)
    if n_qubits is not None:
        _validate_cp_term_bounds(parity_terms, phase_terms, n_qubits=n_qubits)
    predicted_ops = _cp_action_expanded_op_count(parity_terms, phase_terms)
    if predicted_ops > _DEFAULT_CP_ACTION_MAX_EXPANDED_OPS:
        raise ValueError(
            "compact CP action lowering requires "
            f"{predicted_ops} expanded operations; "
            f"the safety limit is {_DEFAULT_CP_ACTION_MAX_EXPANDED_OPS}"
        )
    ops: list[tuple[object, ...]] = []
    for support, angle, _label in parity_terms:
        ops.extend(_xor_phase_to_ops(support, angle))
    for controls, target, angle in phase_terms:
        ops.extend(_phase_to_ops(controls, target, angle))
    return float(global_phase), ops


def _single_qubit_gate_angle(gate: str, mult: int = 1) -> float | None:
    """Return the phase angle for one compact physical Z generator gate."""
    base, parsed_mult, _controls = _split_phase_label(str(gate))
    angle = _cp_symbol_angle(base)
    if angle is None:
        return None
    return float(int(mult) * int(parsed_mult)) * float(angle)


def _physical_z_generator_to_gate_tuples(z_generator: str) -> list[tuple[object, ...]]:
    """Parse compact physical Z-generator text into one-qubit gate tuples."""
    out: list[tuple[object, ...]] = []
    pattern = re.compile(
        r"(?P<label>RZ_PI_[0-9]+(?:\^[0-9]+)?|T\^\(1/[0-9]+\)[0-9]*|[A-Z]+[0-9]*)(?P<groups>(?:\[[0-9]+\])*)"
    )
    for match in pattern.finditer(str(z_generator).strip()):
        base, mult, controls = _split_phase_label(match.group("label"))
        if controls:
            continue
        out.extend((base, int(raw) + 1, int(mult)) for raw in re.findall(r"\[([0-9]+)\]", match.group("groups")))
    return out


def physical_z_generator_ops(z_generator: str, n_qubits: int) -> list[tuple[object, ...]]:
    """The one-qubit phase gates of a compact physical Z generator such as `S[0][3] S3[1][2]`."""
    ops: list[tuple[object, ...]] = []
    for gate, q1, mult in _physical_z_generator_to_gate_tuples(z_generator):
        angle = _single_qubit_gate_angle(str(gate), int(mult))
        if angle is not None and 0 <= int(q1) - 1 < int(n_qubits):
            ops.extend(_phase_to_ops([], int(q1) - 1, angle))
    return ops


def transversal_diagonal_generators(
    SX,
    LX,
    SZ=None,
    t=3,
    compact=True,
    profile: bool = False,
    threads: int = 0,
    tmp_dir: str | None = None,
):
    """Return transversal diagonal generators.

    Runs the native C++ commutator kernel. `threads`
    sets the native OpenMP thread count (`0` keeps the runtime default);
    a helper run writes its input files under `tmp_dir`.
    """
    data = CommMethodData(
        SX,
        LX,
        SZ,
        t,
        compact=compact,
        profile=bool(profile),
        threads=threads,
        tmp_dir=tmp_dir,
    )
    z_list = [str(z).strip() for z in list(data.get("z_strings", []))]
    action_list = [str(a).strip() for a in list(data.get("logical_actions", []))]
    physical_vectors = np.asarray(data.get("K_L", []), dtype=np.int64)
    physical_rows = int(physical_vectors.shape[0]) if physical_vectors.ndim == 2 else 0
    if physical_vectors.ndim not in (1, 2) or (physical_vectors.ndim == 1 and physical_vectors.size):
        raise ValueError(f"CSS-logical physical vectors must be a 2-D row matrix, got shape {physical_vectors.shape}")
    if not (len(z_list) == len(action_list) == physical_rows):
        # Each Z generator, its logical action, and its physical phase vector
        # describe the same gate; a mismatch is a malformed engine result, not
        # a prefix to truncate silently.
        raise ValueError(
            "CSS-logical result rows are misaligned: "
            f"{len(z_list)} Z generators, {len(action_list)} logical actions, {physical_rows} physical vectors"
        )
    n = len(z_list)
    return {
        "z_generators": z_list,
        "logical_actions": action_list,
        "physical_vectors": physical_vectors.reshape(n, -1).tolist() if n else [],
        "identity_vectors": np.asarray(data.get("K_M", []), dtype=np.int64).tolist(),
        "logical_action_representation": str(data.get("logical_action_representation", "dense_cp_v1")),
        "materialized_logical_orbit": bool(data.get("materialized_logical_orbit", True)),
        "level": int(t),
        "count": int(n),
        "backend_impl": str(data.get("backend_impl", "css_logical_comm")),
        "backend_profile": data.get("backend_profile", {}),
    }


__all__ = [
    "CommMethodData",
    "DiagLOActionsData",
    "diagonal_action_to_gate_tuples",
    "format_transversal_diagonal_report",
    "transversal_diagonal_generators",
]
