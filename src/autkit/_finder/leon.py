"""Leon `desauto -iso -code` code-isomorphism runner.

Writes both codes and their invariant rows in Cayley format, runs the working
Desauto binary resolved by the search engines, and validates the returned
permutation against both row spaces.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import uuid

import numpy as np

from .._linalg.gf2_rref import gf2_rref_rows
from ..automorphism import native_runtime
from ..automorphism.code_isomorphism_search import validate_binary_code_isomorphism
from ..automorphism.desauto import _desauto_base_size_exhausted_trigger, _desauto_base_size_retry_value
from ..automorphism.leon_compat import parse_leon_permutation_text, write_cayley_matrix
from ..automorphism.native_runtime import _run_captured_process
from ..automorphism.permutation_validation import image_permutation_to_inverse_indices
from ..bindings import _runtime as _binding_runtime
from ..matrix_io import as_bin_matrix
from ..runtime import runtime_paths as _runtime_paths
from ..runtime.deadline import DeadlineExceeded, subprocess_timeout
from ..runtime.runtime_paths import scratch_dir

# Cayley library variable name shared by every matrix file passed to desauto.
_CAYLEY_VAR = "Mat"


def run_leon_code_isomorphism(
    code_left: np.ndarray,
    code_right: np.ndarray,
    vectors_left: np.ndarray,
    vectors_right: np.ndarray,
    *,
    desauto_path: str | None = None,
    desauto_base_size: int = 0,
    desauto_strong_gens: int = 0,
    desauto_reduce_threshold: int = 0,
    desauto_max_word_length: int = 0,
    tmp_dir: str | None = None,
    output_path: str | None = None,
    keep_files: bool = False,
) -> dict[str, object]:
    """Run Leon `desauto -iso -code` and return normalized payload.

    Return code semantics:
    - `0`: codes are isomorphic (an isomorphism permutation is produced)
    - `1`: codes are not isomorphic

    Permutation semantics:
    - `desauto` emits a mapping from left-code columns to right-code columns.
    - `permutation_left_to_right` exposes this raw mapping.
    - `permutation` and `permutation_right_to_left` are the inverse map in
      NumPy indexing form.
    - NumPy application form:
      `rowspace(code_right) == rowspace(code_left[:, permutation_right_to_left])`.
    """
    tmp_dir = scratch_dir(tmp_dir)
    C_left = as_bin_matrix(code_left)
    C_right = as_bin_matrix(code_right)
    V_left = as_bin_matrix(vectors_left)
    V_right = as_bin_matrix(vectors_right)

    if C_left.shape[1] != C_right.shape[1]:
        raise ValueError("code_left and code_right must have the same number of columns")
    if V_left.shape[1] != C_left.shape[1] or V_right.shape[1] != C_right.shape[1]:
        raise ValueError("vectors must match the code column count")

    input_rows_left = int(C_left.shape[0])
    input_rows_right = int(C_right.shape[0])
    C_left = gf2_rref_rows(C_left).astype(np.int8, copy=False)
    C_right = gf2_rref_rows(C_right).astype(np.int8, copy=False)
    rank_left = int(C_left.shape[0])
    rank_right = int(C_right.shape[0])
    if rank_left != rank_right:
        return {
            "status": "ok",
            "isomorphic": False,
            "cols": int(C_left.shape[1]),
            "rank_left": rank_left,
            "rank_right": rank_right,
            "input_rows_left": input_rows_left,
            "input_rows_right": input_rows_right,
            "permutation_right_to_left": None,
            "permutation_left_to_right": None,
            "mapping_verified": False,
            "method": "analytic-rank-mismatch",
            "return_code": 1,
            "iso_file": None,
        }
    if rank_left == 0:
        if np.any(V_left) or np.any(V_right):
            raise ValueError("rank-zero codes require all supplied invariant vectors to be zero")
        identity = list(range(int(C_left.shape[1])))
        return {
            "status": "ok",
            "isomorphic": True,
            "cols": int(C_left.shape[1]),
            "rank_left": 0,
            "rank_right": 0,
            "input_rows_left": input_rows_left,
            "input_rows_right": input_rows_right,
            "permutation_right_to_left": identity,
            "permutation_left_to_right": identity,
            "mapping_verified": True,
            "method": "analytic-zero-code-isomorphism",
            "return_code": 0,
            "iso_file": None,
        }
    if int(V_left.shape[0]) == 0 or int(V_right.shape[0]) == 0:
        if int(V_left.shape[0]) != int(V_right.shape[0]):
            raise ValueError("both invariant-vector sets must be empty or both must be non-empty")
        # Leon's Cayley reader cannot represent a zero-row matrix. The single
        # zero vector is fixed by every coordinate permutation and therefore
        # expresses the same absence of an additional invariant constraint.
        V_left = np.zeros((1, int(C_left.shape[1])), dtype=np.int8)
        V_right = np.zeros((1, int(C_right.shape[1])), dtype=np.int8)

    _runtime_paths.ensure_dir(tmp_dir)
    tag = f"bind_codeiso_{os.getpid()}_{uuid.uuid4().hex}"
    c1_name = f"{tag}_C1"
    c2_name = f"{tag}_C2"
    v1_name = f"{tag}_V1"
    v2_name = f"{tag}_V2"
    iso_name = f"{tag}_Iso"
    c1_path = os.path.join(tmp_dir, c1_name)
    c2_path = os.path.join(tmp_dir, c2_name)
    v1_path = os.path.join(tmp_dir, v1_name)
    v2_path = os.path.join(tmp_dir, v2_name)
    iso_path = os.path.join(tmp_dir, iso_name)
    try:
        write_cayley_matrix(c1_path, C_left, var_name=_CAYLEY_VAR)
        write_cayley_matrix(c2_path, C_right, var_name=_CAYLEY_VAR)
        write_cayley_matrix(v1_path, V_left, var_name=_CAYLEY_VAR)
        write_cayley_matrix(v2_path, V_right, var_name=_CAYLEY_VAR)

        desauto_cmd, desauto_note = native_runtime.resolve_working_desauto_path(desauto_path, tmp_dir=tmp_dir)
        # Leon's permutation degree: the coordinates plus the invariant rows.
        degree = int(C_left.shape[1]) + int(V_left.shape[0])
        base_size = int(desauto_base_size)
        while True:
            cmd = [desauto_cmd, "-iso", "-code", "-i"]
            _binding_runtime.append_desauto_runtime_args(
                cmd,
                desauto_base_size=base_size,
                desauto_strong_gens=int(desauto_strong_gens),
                desauto_reduce_threshold=int(desauto_reduce_threshold),
                desauto_max_word_length=int(desauto_max_word_length),
            )
            cmd.extend([f"{name}::{_CAYLEY_VAR}" for name in (c1_name, c2_name, v1_name, v2_name)] + [iso_name])
            # Bounded by the call deadline only.
            timeout_val, _bound = subprocess_timeout(0.0)
            try:
                proc = _run_captured_process(cmd, cwd=tmp_dir, timeout_sec=timeout_val)
            except subprocess.TimeoutExpired as ex:
                raise DeadlineExceeded("desauto -iso -code reached the call deadline") from ex
            if proc.returncode in (0, 1):
                break
            failure = f"{proc.stderr}\n{proc.stdout}"
            # A base overflow climbs the same -mb ladder as the automorphism search.
            next_base_size = (
                _desauto_base_size_retry_value(failure, base_size, degree)
                if _desauto_base_size_exhausted_trigger(failure)
                else 0
            )
            if next_base_size <= 0:
                raise RuntimeError(
                    f"desauto -iso -code failed rc={proc.returncode}; stderr={proc.stderr.strip()!r}; "
                    f"stdout={proc.stdout.strip()!r}"
                )
            base_size = next_base_size

        isomorphic = proc.returncode == 0
        perm = None
        perm_lr = None
        out_file = None
        if isomorphic:
            if not os.path.exists(iso_path):
                raise RuntimeError("desauto reported isomorphic but produced no isomorphism file")
            with open(iso_path) as f:
                txt = f.read()
            p_lr = parse_leon_permutation_text(txt, degree=int(C_left.shape[1]))
            perm_lr = p_lr.tolist()
            p_rl = image_permutation_to_inverse_indices(
                p_lr,
                int(p_lr.size),
                name="Leon isomorphism permutation",
            )
            perm = p_rl.tolist()
            if not validate_binary_code_isomorphism(C_left, C_right, perm):
                raise RuntimeError("desauto reported isomorphic but returned an invalid GF(2) rowspace mapping")
            if output_path:
                shutil.copyfile(iso_path, output_path)
                out_file = output_path
            elif keep_files:
                out_file = iso_path

        payload = {
            "status": "ok",
            "isomorphic": bool(isomorphic),
            "cols": int(C_left.shape[1]),
            "rank_left": rank_left,
            "rank_right": rank_right,
            "input_rows_left": input_rows_left,
            "input_rows_right": input_rows_right,
            "permutation_right_to_left": perm,
            "permutation_left_to_right": perm_lr,
            "mapping_verified": bool(isomorphic),
            "method": "leon-code-isomorphism",
            "return_code": int(proc.returncode),
            "iso_file": out_file,
            "desauto_base_size": max(0, base_size),
            "desauto_strong_gens": max(0, int(desauto_strong_gens)),
            "desauto_reduce_threshold": max(0, int(desauto_reduce_threshold)),
            "desauto_max_word_length": max(0, int(desauto_max_word_length)),
        }
        _runtime_paths.attach_desauto_resolution(
            payload,
            requested=str(desauto_path) if desauto_path is not None else "desauto",
            resolved=str(desauto_cmd),
            note=str(desauto_note),
        )
        return payload
    finally:
        if not keep_files:
            for p in (c1_path, c2_path, v1_path, v2_path, iso_path):
                with contextlib.suppress(OSError):
                    os.remove(p)
