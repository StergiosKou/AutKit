"""Native conversion of automorphism permutations into exact Clifford actions."""

import hashlib
import json

import numpy as np
import pytest
from _code_fixtures import CODE_422, REPO_CODES, _block_perm, _split_symp, corpus, css_rows

from autkit.logical.group import _native
from autkit.quantum.pauli_tableau import binary_block_text, binary_row_text, run_automorphism_actions_native


def _action_blocks(payload: dict) -> tuple[list[str], list[str], list[str]]:
    """The `Us`, `UAct` and `Up` text of each generator of an action payload."""
    gens = payload["generators"]
    return (
        [binary_block_text(g.get("us", [])) for g in gens],
        [binary_block_text(g.get("uact", [])) for g in gens],
        [binary_row_text(g.get("up", [])) for g in gens],
    )


def test_automorphism_actions_report_round_trip_and_compact_payload() -> None:
    """[[4,2,2]] block permutations convert, format and parse; compact payloads drop only ``us``."""
    S = css_rows(CODE_422)[0]
    n = S.shape[1] // 2
    plist = np.vstack([_block_perm(n, [0, 1, 2]), _block_perm(n, [1, 0, 2]), _block_perm(n, [2, 0, 1])])
    empty = np.zeros((0, S.shape[1]), dtype=np.int8)
    full = run_automorphism_actions_native(S, empty, plist)
    assert full["backend_impl"] == "automorphism_actions"
    assert len(full["generators"]) == len(plist)
    assert all(len(blocks) == len(plist) for blocks in _action_blocks(full))
    compact = run_automorphism_actions_native(S, empty, plist, include_physical_symplectic=False)
    assert compact["physical_symplectic_included"] is False
    for full_gen, compact_gen in zip(full["generators"], compact["generators"], strict=True):
        assert "us" in full_gen and {k: v for k, v in full_gen.items() if k != "us"} == compact_gen


# ---------------------------------------------------------------------------
# Golden payload SHA pins captured from the byte-matrix reference binary. The
# packed-uint64 kernel must reproduce them exactly.
# The canonical payload drops `backend_impl` and the `logical_basis` array.
# ---------------------------------------------------------------------------


def _canonical_payload_sha(s, logical, plist, *, include_us: bool = True) -> str:
    payload = run_automorphism_actions_native(s, logical, plist, include_physical_symplectic=include_us)
    assert payload.get("backend_impl") == "automorphism_actions"
    canon = {k: v for k, v in payload.items() if k not in ("backend_impl", "logical_basis")}
    return hashlib.sha256(json.dumps(canon, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_automorphism_actions_payload_pin_422_block_and_nonblock() -> None:
    from autkit.quantum.css_code import css_code

    sx, lx, sz, lz = css_code("1111", "0101\n0011")
    s = _split_symp(sx, sz)
    logical = _split_symp(lx, lz)
    n = int(s.shape[1] // 2)
    block3 = np.vstack([_block_perm(n, o) for o in ([0, 1, 2], [1, 0, 2], [2, 0, 1])])
    assert (
        _canonical_payload_sha(s, logical, block3) == "fcc3c6f0e816ae06fcd1602c0e0ba6dff0e38f17e322affc31bb1c4885269a9e"
    )
    base = np.asarray([1, 0, 2, 3], dtype=np.int64)
    nonblock = np.concatenate([base, base + n, base + 2 * n]).reshape(1, -1)
    assert (
        _canonical_payload_sha(s, logical, nonblock)
        == "7ec7ceececa7525edb1c654545aeaf4b8f912890fb26ae84d9f595b75ba36f24"
    )


@pytest.mark.medium
def test_automorphism_actions_payload_pin_golay() -> None:
    s = corpus("codetables/n23k1")["s"].astype(np.int8)
    n = int(s.shape[1] // 2)
    logical = np.zeros((0, 2 * n), dtype=np.int8)
    plist = np.vstack([_block_perm(n, o) for o in ([0, 1, 2], [1, 0, 2], [2, 0, 1])])
    assert (
        _canonical_payload_sha(s, logical, plist) == "017812203a9b1fb22c154cc235100a5a01f56175e122ad3d0aedf4b8b3f319e8"
    )


@pytest.mark.medium
def test_automorphism_actions_payload_pin_bb24() -> None:
    from autkit.quantum.css_code import resolve_css_code_inputs

    case = REPO_CODES / "qgpu/n24_k8_d3"
    sx, lx, sz, lz = resolve_css_code_inputs(hx=str(case / "hx.npy"), hz=str(case / "hz.npy"))
    s = _split_symp(sx, sz)
    logical = _split_symp(lx, lz)
    n = int(s.shape[1] // 2)
    plist = np.vstack([_block_perm(n, o) for o in ([0, 1, 2], [1, 0, 2], [2, 0, 1])])
    assert (
        _canonical_payload_sha(s, logical, plist) == "e5cecdf8b82c94bf6e32c9386aabddb1c6af24aca69a0f61be55f94411937161"
    )


# ---------------------------------------------------------------------------
# tb-mode=2: malformed E/EInv shapes are rejected before indexed access.
# ---------------------------------------------------------------------------


def _run_tbmode2(e, einv, perms):
    """Run the native conversion on n=2 tb-mode=2 inputs (T=I4)."""
    ident4 = np.eye(4, dtype=np.uint8)
    return _native().automorphism_actions(
        ident4[:2],
        np.zeros((0, 4), dtype=np.uint8),
        ident4,
        np.zeros((1, 4), dtype=np.int64),
        np.asarray(e, dtype=np.uint8),
        np.asarray(einv, dtype=np.uint8),
        np.asarray(perms, dtype=np.int64),
        0,
        2,
        True,
    )


def test_automorphism_actions_tbmode2_identity_and_malformed_shapes() -> None:
    """E = EInv = I4: perms [0,1,2,3] and [1,0,3,2] are the qubit permutations [0,1] and [1,0]."""
    ident4 = np.eye(4, dtype=int)
    payload = _run_tbmode2(ident4, ident4, [[0, 1, 2, 3], [1, 0, 3, 2]])
    assert payload["status"] == "ok" and payload["tb_mode"] == 2 and payload["generator_count"] == 2
    for gen, want_perm in zip(payload["generators"], [[0, 1], [1, 0]], strict=True):
        assert gen["qubit_permutation"] == want_perm
        assert gen["single_qubit_cliffords"] == ["I", "I"]
        assert gen["us_is_symplectic"] and gen["mapped_stabilizers_sign_ok"] and gen["mapped_logicals_sign_ok"]
    with pytest.raises(RuntimeError, match="tb-mode=2"):
        _run_tbmode2(ident4, np.eye(6, dtype=int), [[0, 1, 2, 3]])


@pytest.mark.medium
def test_qpcm_search_feeds_native_actions_without_skipping_generators() -> None:
    """The [[4,2,2]] QPCM group (order 144) converts entirely through the native helper."""
    from _automorphism_cli_test_utils import require_automorphisms_backend

    from autkit.quantum.pauli_tableau import automorphism_generator_is_valid, run_qpcm_automorphism_native

    require_automorphisms_backend()
    S = css_rows(CODE_422)[0]
    plist, order, _ = run_qpcm_automorphism_native(S, seed=7, threads=1)
    payload = run_automorphism_actions_native(S, np.zeros((0, S.shape[1]), dtype=np.int8), plist)
    assert payload["backend_impl"] == "automorphism_actions"
    assert int(order) == 144
    assert len(payload["generators"]) == len(plist) > 0
    assert all(automorphism_generator_is_valid(gen)[0] for gen in payload["generators"])


@pytest.mark.medium
def test_native_actions_synthesize_exact_clifford_circuits() -> None:
    """Physical and logical actions synthesize to {H,S,CZ,CX} QASM with no fallback text."""
    from autkit.logical.gate_export import ops_to_qasm, ops_to_text
    from autkit.quantum.pauli_tableau import apply_pauli_operations, symplectic_to_clifford_ops

    def gates(symp):
        n_qubits, ops = symplectic_to_clifford_ops(symp)
        assert n_qubits > 0
        assert {str(op[0]).lower() for op in ops} <= {"h", "s", "cz", "cx"}
        return n_qubits, ops

    gates(np.eye(4, dtype=np.int8))
    S = css_rows(CODE_422)[0]
    n = S.shape[1] // 2
    plist = np.vstack([_block_perm(n, o) for o in ([0, 1, 2], [1, 0, 2], [2, 0, 1])])
    payload = run_automorphism_actions_native(S, np.zeros((0, S.shape[1]), dtype=np.int8), plist)
    symplectics, logicals, corrections = _action_blocks(payload)
    assert logicals
    for symp, correction, logical in zip(symplectics, corrections, logicals):
        n_phys, physical_ops = gates(symp)
        paulis = [
            (gate.strip().lower(), index)
            for index, gate in enumerate(apply_pauli_operations(str(correction)))
            if gate.strip().lower() in {"x", "y", "z"}
        ]
        n_log, logical_ops = gates(logical)
        texts = [ops_to_qasm(paulis + physical_ops, n_qubits=n_phys, label="physical")]
        texts += [ops_to_qasm(logical_ops, n_qubits=n_log, label="logical")]
        assert all(text.startswith("OPENQASM 2.0;") for text in texts)
        assert "physical circuit" in ops_to_text(physical_ops, n_qubits=n_phys, label="physical")
