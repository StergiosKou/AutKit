"""Runtime I/O: binary matrix packing and readers, sparse inputs that never densify, and atomic artifact writers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import corpus

from autkit._linalg import gf2_matmul as gf2_matmul_module
from autkit._linalg.packing import pack_rows
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import native_runtime
from autkit.bindings import _runtime as binding_runtime
from autkit.matrix_io import read_binary_matrix_file
from autkit.runtime import matrix_runtime_io as mrio
from autkit.runtime._artifact_io import write_json


def _sample_matrix(rows: int, cols: int) -> np.ndarray:
    data = np.arange(rows * cols, dtype=np.int64).reshape(rows, cols)
    return (data % 3 == 0).astype(np.int8)


# --------------------------------------------------------------------------
# Dense matrix formats
# --------------------------------------------------------------------------
def test_word_packing_and_binary_blobs_round_trip(tmp_path: Path) -> None:
    matrix = _sample_matrix(3, 70)
    packed = pack_rows(mrio.as_bin_matrix(matrix, dtype=np.uint8))
    assert packed.shape == (3, 2)
    assert np.array_equal(mrio.unpack_bin_matrix_words(*matrix.shape, packed), matrix)
    blob = mrio.matrix_binary_blob(matrix)
    for view_dtype in (np.uint8, np.uint64):
        assert np.array_equal(mrio.read_matrix_binary_blob_packed(blob.view(view_dtype)).dense(), matrix)
    for name in ("matrix.txt", "matrix.bmat"):
        mrio.write_native_matrix(str(tmp_path / name), matrix, prefer_binary_suffix=True)
        assert np.array_equal(mrio.read_native_matrix(str(tmp_path / name)), matrix)
    # A stale header row count keeps the rows actually parsed.
    stale = tmp_path / "stale_header.txt"
    stale.write_text("1 4\n1 0 1 0\n0 1 0 1\n", encoding="utf-8")
    assert np.array_equal(mrio.read_native_matrix(str(stale)), [[1, 0, 1, 0], [0, 1, 0, 1]])


@pytest.mark.parametrize("shape", [(0, 0), (0, 65), (3, 0)])
def test_empty_binary_matrices_still_validate_payload_length(tmp_path: Path, shape: tuple[int, int]) -> None:
    blob = mrio.matrix_binary_blob(np.zeros(shape, dtype=np.uint8)).tobytes()
    path = tmp_path / "empty.bmat"
    path.write_bytes(blob)
    assert mrio.read_matrix_binary_blob_packed(blob).shape == shape
    assert mrio.try_read_matrix_binary(str(path)).shape == shape
    path.write_bytes(blob + b"\x00")
    with pytest.raises(ValueError, match="payload length"):
        mrio.read_matrix_binary_blob_packed(blob + b"\x00")
    with pytest.raises(ValueError, match="payload length"):
        mrio.try_read_matrix_binary(str(path))


def test_text_files_take_an_optional_header_that_must_match(tmp_path: Path) -> None:
    expected = np.asarray([[1, 0, 1], [0, 1, 1]], dtype=np.int8)
    headerless = tmp_path / "headerless.txt"
    headerless.write_text("1 0 1\n0 1 1\n", encoding="utf-8")
    headered = tmp_path / "headered.txt"
    headered.write_text("2 3\n101\n011\n", encoding="utf-8")
    assert np.array_equal(read_binary_matrix_file(headerless), expected)
    assert np.array_equal(read_binary_matrix_file(headered), expected)
    two_columns = tmp_path / "two_columns.txt"
    two_columns.write_text("1 0\n0 1\n", encoding="utf-8")
    assert np.array_equal(read_binary_matrix_file(two_columns), np.eye(2, dtype=np.int8))
    bad_npy = tmp_path / "bad.npy"
    np.save(bad_npy, np.asarray([1, 0, 1], dtype=np.int8))
    with pytest.raises(ValueError, match="must be 2D"):
        read_binary_matrix_file(bad_npy)
    bad_header = tmp_path / "bad_header.txt"
    bad_header.write_text("1 2\n1 0\n0 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the 2x2 rows"):
        read_binary_matrix_file(bad_header)


def test_matrix_market_reads_integer_and_pattern_and_rejects_symmetric(tmp_path: Path) -> None:
    expected = np.asarray([[1, 0, 1], [0, 1, 0]], dtype=np.int8)
    integer = tmp_path / "integer.mtx"
    integer.write_text(
        "%%MatrixMarket matrix coordinate integer general\n% comment\n2 3 3\n1 1 1\n1 3 1\n\n2 2 1\n",
        encoding="utf-8",
    )
    pattern = tmp_path / "pattern.mtx"
    pattern.write_text("%%MatrixMarket matrix coordinate pattern general\n2 3 3\n1 1\n1 3\n2 2\n", encoding="utf-8")
    assert np.array_equal(read_binary_matrix_file(integer), expected)
    assert np.array_equal(read_binary_matrix_file(pattern), expected)
    symmetric = tmp_path / "symmetric.mtx"
    symmetric.write_text("%%MatrixMarket matrix coordinate integer symmetric\n2 2 1\n2 1 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported Matrix Market header"):
        read_binary_matrix_file(symmetric)


# --------------------------------------------------------------------------
# Sparse inputs: exact semantics, bit-exact packing, never densified
# --------------------------------------------------------------------------
def test_as_bin_matrix_owns_its_copy_and_keeps_sparse_duplicate_semantics() -> None:
    sparse = pytest.importorskip("scipy.sparse")
    dense = _sample_matrix(5, 11)
    for format_name in ("csr_matrix", "csc_matrix", "coo_matrix"):
        converted = mrio.as_bin_matrix(getattr(sparse, format_name)(dense))
        assert converted.dtype == np.int8 and np.array_equal(converted, dense)
    matrix = np.asarray([[1, 0, 0], [1, 0, 1]], dtype=np.int64)
    for dtype in (np.bool_, np.int64):
        converted = mrio.as_bin_matrix(matrix, dtype=dtype)
        assert converted.dtype == np.dtype(dtype) and converted.flags.owndata
        assert not np.shares_memory(converted, matrix)
    # Explicit zeros summed with a one stay one; caller arrays are untouched.
    coords = (np.asarray([0, 0, 1, 1]), np.asarray([0, 0, 1, 1]))
    coo = sparse.coo_matrix((np.asarray([1.0, 0.0, 0.0, 0.0]), coords), shape=(2, 2))
    original = (coo.row.copy(), coo.col.copy(), coo.data.copy())
    assert np.array_equal(mrio.as_bin_matrix(coo), [[1, 0], [0, 0]])
    for before, after in zip(original, (coo.row, coo.col, coo.data)):
        assert np.array_equal(before, after)


def test_sparse_word_packing_matches_dense_path_on_fuzzed_inputs() -> None:
    sparse = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(20260724)
    edge_shapes = [(0, 0), (0, 17), (13, 0), (1, 1), (1, 65), (67, 1), (3, 70)]
    dtypes = (np.bool_, np.int8, np.int64, np.uint16, np.float64)
    for case in range(120):
        if case < len(edge_shapes):
            rows, cols = edge_shapes[case]
        else:
            rows, cols = int(rng.integers(0, 73)), int(rng.integers(0, 193))
        max_entries = rows * cols
        entry_count = 0 if max_entries == 0 else int(rng.integers(0, min(4 * max_entries, 400) + 1))
        flat = rng.choice(max_entries, size=min(entry_count, max_entries), replace=False) if max_entries else []
        flat = np.asarray(flat, dtype=np.int64)
        row_indices = flat // cols if cols else np.zeros(0, dtype=np.int64)
        col_indices = flat % cols if cols else np.zeros(0, dtype=np.int64)
        data = rng.integers(0, 2, size=flat.size, dtype=np.int8).astype(dtypes[case % len(dtypes)])
        matrix = sparse.coo_matrix((data, (row_indices, col_indices)), shape=(rows, cols))
        matrix = matrix.asformat(("coo", "csr", "csc")[case % 3])
        expected = pack_rows(mrio.as_bin_matrix(matrix, dtype=np.uint8))
        observed = mrio.pack_bin_matrix_words_sparse(matrix)
        assert observed.shape == expected.shape and np.array_equal(observed, expected), (case, matrix.format)


def _no_dense_csr(dense: np.ndarray):
    sparse = pytest.importorskip("scipy.sparse")

    class NoDenseCsr(sparse.csr_matrix):
        def toarray(self, *args, **kwargs):
            raise AssertionError("sparse input must not call toarray")

    return NoDenseCsr(dense)


def _random_ge_binary_lane(matrix, dense, tmp_path, monkeypatch, *, store: bool) -> None:
    if not native_runtime._automorphism_native_extension_available():
        pytest.skip("native automorphisms binding unavailable")
    extra = {"store_out": tmp_path / "rows.cw.npz", "engine_options": {"store_only": True}} if store else {}
    payload, rows = af.find_low_weight_codewords(
        matrix, low_weight_method="random-ge", max_exhaustive_rows=0, trials=1, stab_trials=0, stab_target=0,
        low_weight_class_count=1, threads=1, tb=1, **extra,
    )  # fmt: skip
    assert payload["status"] == "ok" and payload["binding_io"] == "direct_bmat"
    assert (tmp_path / "rows.cw.npz").is_file() if store else rows.shape[1] == dense.shape[1]


def _stern_lane(matrix, dense, tmp_path, *, store: bool) -> None:
    extra = {"store_out": tmp_path / "rows.cw.npz", "engine_options": {"store_only": True}} if store else {}
    payload, rows = af.find_low_weight_codewords(
        matrix, low_weight_method="stern", max_exhaustive_rows=0, trials=4, stab_trials=0, stab_target=0,
        low_weight_class_count=1, threads=1, tb=1, **extra,
    )  # fmt: skip
    assert payload["status"] == "ok"
    assert (tmp_path / "rows.cw.npz").is_file() if store else rows.shape[1] == dense.shape[1]


@pytest.mark.parametrize("lane", ["blob-and-writer", "random-ge", "random-ge-store", "stern", "stern-store"])
def test_sparse_binary_lanes_do_not_densify(monkeypatch, tmp_path: Path, lane: str) -> None:
    dense = (np.arange(6 * 67).reshape(6, 67) % 13 == 0).astype(np.int8)
    matrix = _no_dense_csr(dense)
    if lane == "blob-and-writer":
        assert np.array_equal(mrio.matrix_binary_blob(matrix), mrio.matrix_binary_blob(dense))
        mrio.write_native_matrix(str(tmp_path / "matrix.bmat"), matrix)
        assert np.array_equal(mrio.read_native_matrix(str(tmp_path / "matrix.bmat")), dense)
    elif lane.startswith("stern"):
        _stern_lane(matrix, dense, tmp_path, store=lane == "stern-store")
    else:
        _random_ge_binary_lane(matrix, dense, tmp_path, monkeypatch, store=lane == "random-ge-store")


def _write_mtx(path: Path, dense: np.ndarray) -> Path:
    rows, cols = np.nonzero(dense)
    entries = "".join(f"{r + 1} {c + 1}\n" for r, c in zip(rows.tolist(), cols.tolist(), strict=True))
    path.write_text(
        f"%%MatrixMarket matrix coordinate pattern general\n{dense.shape[0]} {dense.shape[1]} {len(rows)}\n{entries}",
        encoding="utf-8",
    )
    return path


def _forbid_densification(monkeypatch) -> None:
    sparse = pytest.importorskip("scipy.sparse")

    def refuse(*_args, **_kwargs):
        raise AssertionError("a sparse or Matrix Market input was densified")

    for name in ("csr_matrix", "csc_matrix", "coo_matrix", "csr_array", "csc_array", "coo_array"):
        monkeypatch.setattr(getattr(sparse, name), "toarray", refuse)
        monkeypatch.setattr(getattr(sparse, name), "todense", refuse)
    monkeypatch.setattr("autkit.matrix_io._read_mtx_matrix", refuse)


def _low_weight_input_cases() -> list[tuple[str, np.ndarray, int]]:
    hx = np.asarray(corpus("qgpu/n24_k8_d3")["hx"], dtype=np.int8)
    stabilizers = np.asarray(corpus("codetables_qecc/n75k5")["s"], dtype=np.int8)
    return [("qgpu-hx", hx, 1), ("qecc-n75k5", stabilizers, 2)]


@pytest.mark.parametrize("method", ["stern", "random-ge"])
@pytest.mark.parametrize("case", [0, 1], ids=["binary", "symplectic"])
@pytest.mark.usefixtures("pinned_memory_budget")
def test_sparse_and_matrix_market_low_weight_inputs_match_dense_without_densifying(
    monkeypatch, tmp_path: Path, method: str, case: int
) -> None:
    """CSR, CSC, COO and `.mtx` inputs return the dense input's rows and evidence and are never densified."""
    sparse = pytest.importorskip("scipy.sparse")
    _name, dense, tb = _low_weight_input_cases()[case]
    shared = {"low_weight_method": method, "completion_mode": "off", "trials": 24, "seed": 5, "threads": 1,
              "tb": tb, "low_weight_class_count": 2, "low_weight_timeout_sec": 30, "timeout_sec": None}  # fmt: skip
    expected_payload, expected_rows = af.find_low_weight_codewords(dense, **shared)
    assert len(expected_rows)
    inputs = {
        "csr": sparse.csr_matrix(dense),
        "csc": sparse.csc_matrix(dense),
        "coo": sparse.coo_matrix(dense),
        "mtx": str(_write_mtx(tmp_path / "matrix.mtx", dense)),
    }
    _forbid_densification(monkeypatch)
    for label, matrix in inputs.items():
        payload, rows = af.find_low_weight_codewords(matrix, **shared)
        assert np.array_equal(rows, expected_rows), label
        assert _stable_payload_sha(payload) == _stable_payload_sha(expected_payload), label


@pytest.mark.usefixtures("pinned_memory_budget")
def test_direct_stern_adapter_packs_sparse_input() -> None:
    """`run_stern_low_weight` takes SciPy sparse rows straight to the packed native entry."""
    sparse = pytest.importorskip("scipy.sparse")
    from autkit.low_weight.stern_ge_low_weight import run_stern_low_weight

    for _name, dense, tb in _low_weight_input_cases():
        options = {"trials": 24, "seed": 3, "threads": 1, "tb": tb, "low_weight_class_count": 2}
        expected_payload, expected_rows = run_stern_low_weight(dense, **options)
        payload, rows = run_stern_low_weight(sparse.csr_matrix(dense), **options)
        assert np.array_equal(rows, expected_rows)
        assert _stable_payload_sha(payload) == _stable_payload_sha(expected_payload)


def test_stern_packs_validated_csr_without_validating_again(monkeypatch) -> None:
    sparse = pytest.importorskip("scipy.sparse")
    from autkit.low_weight.stern_ge_low_weight import _packed_sparse_rows

    dense = np.array([[1, 0, 1], [0, 1, 0]], np.int8)
    matrix = sparse.csr_matrix(dense)

    def unexpected(*args, **kwargs):
        pytest.fail("the Stern CSR was already validated and copied")

    monkeypatch.setattr(mrio, "_bin_sparse_csr", unexpected)
    np.testing.assert_array_equal(_packed_sparse_rows(matrix).dense(), dense)


def test_packed_stern_entry_rejects_malformed_words() -> None:
    from autkit.low_weight.stern_ge_low_weight import _stern_ge_lw_native_module

    native = _stern_ge_lw_native_module()
    padded = np.zeros((1, 1), dtype=np.uint64)
    padded[0, 0] = 1 << 5
    with pytest.raises(ValueError, match="past its last column"):
        native.run_stern_ge_low_weight_packed_input(padded, 5, iter_count=1, threads=1)
    with pytest.raises(ValueError, match="word count"):
        native.run_stern_ge_low_weight_packed_input(np.zeros((1, 2), dtype=np.uint64), 5, iter_count=1, threads=1)


def test_matrix_market_readers_agree_on_repeated_and_out_of_range_entries(tmp_path: Path) -> None:
    pytest.importorskip("scipy.sparse")
    from autkit.matrix_io import _read_mtx_sparse

    repeated = tmp_path / "repeated.mtx"
    repeated.write_text(
        "%%MatrixMarket matrix coordinate integer general\n2 3 4\n1 1 2\n1 1 1\n2 3 1\n2 3 0\n", encoding="utf-8"
    )
    expected = np.asarray([[1, 0, 0], [0, 0, 0]], dtype=np.int8)
    assert np.array_equal(read_binary_matrix_file(repeated), expected)
    assert np.array_equal(_read_mtx_sparse(repeated).toarray(), expected)
    outside = tmp_path / "outside.mtx"
    outside.write_text("%%MatrixMarket matrix coordinate pattern general\n2 3 1\n0 1\n", encoding="utf-8")
    for reader in (read_binary_matrix_file, _read_mtx_sparse):
        with pytest.raises(ValueError, match="outside the declared 2x3 shape"):
            reader(outside)


def _duplicate_coo():
    sparse = pytest.importorskip("scipy.sparse")
    return sparse.coo_matrix(
        (np.asarray([1, 1], dtype=np.int8), (np.asarray([0, 0]), np.asarray([0, 0]))), shape=(1, 1)
    )


@pytest.mark.parametrize("declared", ["999", "-1", "not_a_count", "0"])
def test_matrix_market_readers_validate_entry_count(tmp_path: Path, declared: str) -> None:
    from autkit.matrix_io import _read_mtx_sparse

    path = tmp_path / "count.mtx"
    path.write_text(f"%%MatrixMarket matrix coordinate pattern general\n2 3 {declared}\n1 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_binary_matrix_file(path)
    pytest.importorskip("scipy.sparse")
    with pytest.raises(ValueError):
        _read_mtx_sparse(path)


def test_matrix_market_deduplication_does_not_flatten_coordinates(tmp_path: Path) -> None:
    from autkit.matrix_io import _read_mtx_sparse

    pytest.importorskip("scipy.sparse")
    path = tmp_path / "wide.mtx"
    path.write_text(f"%%MatrixMarket matrix coordinate pattern general\n5 {2**62} 2\n1 1\n5 1\n", encoding="utf-8")
    matrix = _read_mtx_sparse(path)
    assert matrix.nnz == 2
    assert matrix[0, 0] == matrix[4, 0] == 1


@pytest.mark.parametrize("column", [-1, 3, 64])
def test_sparse_entry_rejects_invalid_csr_indices(column: int) -> None:
    sparse = pytest.importorskip("scipy.sparse")
    matrix = sparse.csr_matrix((np.ones(1, np.int8), np.array([column]), np.array([0, 1])), shape=(1, 3))
    with pytest.raises(ValueError):
        mrio.pack_bin_matrix_words_sparse(matrix)


def _random_ge(matrix, **kwargs):
    return af.find_low_weight_codewords(matrix, low_weight_method="random-ge", trials=1, threads=1, **kwargs)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: mrio.as_bin_matrix(np.asarray([[2, 1]])), "binary 0/1"),
        (lambda: mrio.pack_bin_matrix_words_sparse(_duplicate_coo()), "binary 0/1"),
        (lambda: gf2_matmul_module.gf2_matmul(np.asarray([[3]]), np.asarray([[1]])), "binary 0/1"),
        (lambda: _random_ge(_no_dense_csr(np.asarray([[1, 0, 2]], dtype=np.int8))), "only binary 0/1"),
        (lambda: _random_ge(_duplicate_coo()), "only binary 0/1"),
        (lambda: _random_ge(_no_dense_csr(np.asarray([[1, 0, 0]], dtype=np.int8)), tb=3), "third block equal to X\\+Z"),
    ],
    ids=["dense", "sparse-duplicate", "gf2-matmul", "random-ge-sparse", "random-ge-duplicate", "tripled-layout"],
)
def test_invalid_binary_inputs_are_rejected_without_densifying(call, match: str) -> None:
    pytest.importorskip("scipy.sparse")
    with pytest.raises(ValueError, match=match):
        call()


def _stable_payload_sha(payload: dict[str, object]) -> str:
    timing = {"native_search_sec", "native_drain_sec", "t_ns", "search_seconds", "completion_seconds"}
    timing |= {"cc_walk_seconds", "cc_confirmation_seconds"}
    timing.add("desauto_timeout_sec")  # the time left on the call deadline when Desauto starts

    def stable(value: object) -> object:
        if isinstance(value, dict):
            return {
                key: 0 if key in timing else stable(item)
                for key, item in value.items()
                if not str(key).startswith("time_") and not str(key).endswith("_path")
            }
        return [stable(item) for item in value] if isinstance(value, list) else value

    return hashlib.sha256(json.dumps(stable(payload), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.mark.medium
@pytest.mark.skipif(
    not binding_runtime.has_executable(binding_runtime.DESAUTO_WRAPPER_PATH), reason="the desauto helper is not built"
)
@pytest.mark.parametrize("fixture", ["classical", "qpcm"])
@pytest.mark.usefixtures("pinned_memory_budget")
def test_find_automorphisms_sparse_matches_dense_payload(tmp_path: Path, fixture: str) -> None:
    sparse = pytest.importorskip("scipy.sparse")
    if fixture == "classical":
        matrix, tb, add_b, expected_order = np.ones((1, 4), dtype=np.int8), 1, False, "24"
        vectors = matrix.copy()
    else:
        x_rows = np.asarray([[1, 1, 1, 1], [0, 0, 0, 0]], dtype=np.int8)  # [[4,2,2]]: XXXX, ZZZZ
        z_rows = x_rows[::-1].copy()
        matrix = np.hstack([x_rows, z_rows, x_rows ^ z_rows])
        vectors = np.asarray([matrix[0], matrix[1], matrix[0] ^ matrix[1]], dtype=np.int8)
        tb, add_b, expected_order = 3, True, "144"
    shared = {"vectors": vectors, "backend": "desauto",
              "threads": 1, "tb": tb, "add_b": add_b, "max_generators": -1}  # fmt: skip
    dense_payload = af.find_automorphisms(matrix, tmp_dir=str(tmp_path / "dense"), **shared)
    sparse_matrix = sparse.csr_matrix(matrix)
    toarray_calls = 0
    original_toarray = sparse_matrix.toarray

    def counted_toarray(*args, **kwargs):
        nonlocal toarray_calls
        toarray_calls += 1
        return original_toarray(*args, **kwargs)

    sparse_matrix.toarray = counted_toarray
    sparse_payload = af.find_automorphisms(sparse_matrix, tmp_dir=str(tmp_path / "sparse"), **shared)
    assert toarray_calls == 1
    assert str(dense_payload["order"]) == str(sparse_payload["order"]) == expected_order
    assert _stable_payload_sha(sparse_payload) == _stable_payload_sha(dense_payload)


# --------------------------------------------------------------------------
# Artifact writers
# --------------------------------------------------------------------------
def test_json_writer_is_deterministic(tmp_path) -> None:
    json_path = tmp_path / "nested" / "payload.json"
    write_json(json_path, {"z": 1, "a": [2]})
    assert json_path.read_text(encoding="utf-8") == '{\n  "a": [\n    2\n  ],\n  "z": 1\n}\n'


# --------------------------------------------------------------------------
# Embedding-mode spelling normalisation
# --------------------------------------------------------------------------
