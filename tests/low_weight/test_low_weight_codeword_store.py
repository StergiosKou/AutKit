"""Persisted low-weight codeword stores."""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from _code_fixtures import _rowspace, completed_class_store, corpus, hamming_generator, hamming_parity
from _native_harness import desauto_available as _desauto_binary_available

from autkit import find_low_weight_codewords
from autkit.advanced import compute_weight_enumerator
from autkit.automorphism import automorphism_finder as af
from autkit.automorphism import generation_pipeline, low_weight_feed, native_runtime
from autkit.bindings import _transport
from autkit.low_weight._low_weight_common import LOW_WEIGHT_METHOD_CHOICES
from autkit.quantum import codeword_store

_H74 = hamming_generator(3)
# All 15 nonzero Hamming(7,4) codewords: weight classes {3: 7, 4: 7, 7: 1}.
_H74_CODEWORDS = _rowspace(_H74)[1:]
_GOLAY = corpus("eqr/n24_k12_d8")["h"].astype(np.int8)


def _contains_row(rows: np.ndarray, row: np.ndarray) -> bool:
    return bool(np.any(np.all(np.asarray(rows, dtype=np.int8) == np.asarray(row, dtype=np.int8), axis=1)))


def _histogram(rows: np.ndarray) -> dict[int, int]:
    weights, counts = np.unique(np.asarray(rows, dtype=np.int64).sum(axis=1), return_counts=True)
    return {int(w): int(c) for w, c in zip(weights, counts)}


# ---------------------------------------------------------------------------
# Encoding, refusal, and atomic writes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("storage", ["dense", "packed", "sparse"])
@pytest.mark.parametrize("shape", [None, (0, 4), (1, 0), (0, 0)])
def test_store_round_trips_every_storage(tmp_path: Path, storage: str, shape: tuple[int, int] | None) -> None:
    path = tmp_path / "rows.cw.npz"
    if shape is None:
        vectors = np.asarray([[1, 0, 0, 0, 1, 0, 0, 0, 0], [0, 1, 0, 1, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 1, 0, 0]])
        vectors = vectors.astype(np.int8)
        meta = codeword_store.save_low_weight_codewords(path, vectors, storage=storage, payload={"method": "unit"})
    else:
        vectors = np.zeros(shape, dtype=np.int8)
        meta = codeword_store.save_low_weight_codewords(path, vectors, storage=storage)
    loaded_meta, loaded = codeword_store.load_low_weight_codewords(path)
    np.testing.assert_array_equal(loaded, vectors)
    assert meta["storage"] == loaded_meta["storage"] == storage
    if shape is None:
        assert loaded_meta["payload"]["method"] == "unit"


def test_store_encoding_failure_preserves_existing_destination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "rows-atomic.cw.npz"
    original_rows = np.asarray([[1, 0, 1, 0]], dtype=np.int8)
    codeword_store.save_low_weight_codewords(path, original_rows, storage="packed")
    original_bytes = path.read_bytes()

    def fail_after_partial_write(candidate_path: Path, _arr: np.ndarray, **_kwargs: object) -> None:
        candidate_path.write_bytes(b"partial candidate")
        raise OSError("injected archive write failure")

    monkeypatch.setattr(codeword_store, "_write_archive_file", fail_after_partial_write)
    with pytest.raises(OSError, match="injected archive write failure"):
        codeword_store.save_low_weight_codewords(path, np.asarray([[0, 1, 0, 1]], dtype=np.int8), storage="auto")
    assert path.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    ("storage", "shape", "arrays"),
    [
        ("dense", (1, 4), {"dense": np.asarray([[0, 2, 3, 1]], dtype=np.uint8)}),
        ("dense", (1, 4), {"dense": np.asarray([[0, -1, 257, 1]], dtype=np.int64)}),
        ("dense", (1, 4), {"dense": np.asarray([[0.0, 0.5, 1.0, 0.0]])}),
        ("dense", (1, 4), {"dense": np.zeros((4,), dtype=np.uint8)}),
        ("packed", (1, 4), {"packed": np.asarray([[257]], dtype=np.uint16)}),
        ("packed", (0, 4), {"packed": np.zeros((1, 1), dtype=np.uint8)}),
        ("packed", (1, 0), {"packed": np.zeros((1, 1), dtype=np.uint8)}),
        ("packed", (0, -1), {"packed": np.zeros((0, 0), dtype=np.uint8)}),
        ("sparse", (1, 4), {"indptr": np.asarray([7, 8]), "indices": np.asarray([0])}),
        ("sparse", (1, 4), {"indptr": np.asarray([0, 1]), "indices": np.asarray([], dtype=np.uint8)}),
        ("sparse", (0, 4), {"indptr": np.asarray([1]), "indices": np.asarray([], dtype=np.uint8)}),
        ("sparse", (1, 4), {"indptr": np.asarray([0.0, 1.0]), "indices": np.asarray([0])}),
        ("sparse", (1, 4), {"indptr": np.asarray([0, 1]), "indices": np.asarray([0.5])}),
        ("sparse", (1, 4), {"indptr": np.asarray([0, 1]), "indices": np.asarray([-1])}),
    ],
)
def test_malformed_store_is_refused(
    tmp_path: Path, storage: str, shape: tuple[int, int], arrays: dict[str, np.ndarray]
) -> None:
    path = tmp_path / "malformed.cw.npz"
    metadata = {
        "format": codeword_store.CODEWORD_STORE_FORMAT,
        "version": codeword_store.CODEWORD_STORE_VERSION,
        "storage": storage,
        "rows": shape[0],
        "cols": shape[1],
    }
    np.savez_compressed(path, metadata_json=np.asarray(json.dumps(metadata)), **arrays)
    with pytest.raises(ValueError):
        codeword_store.load_low_weight_codewords(path)
    plain = tmp_path / "not-a-store.npz"
    np.savez(plain, rows=np.eye(3, dtype=np.uint8))
    with pytest.raises(ValueError, match="is not an autkit low-weight codeword store"):
        codeword_store.load_low_weight_codewords(plain)


@pytest.mark.parametrize(
    ("storage", "reserved"), [("packed", "format"), ("packed", "weight_counts"), ("sparse", "rows"), ("auto", "rows")]
)
def test_codeword_store_rejects_reserved_caller_metadata(tmp_path: Path, storage: str, reserved: str) -> None:
    path = tmp_path / "reserved.cw.npz"
    with pytest.raises(ValueError, match=rf"reserved fields: {reserved}$"):
        codeword_store.save_low_weight_codewords(
            path, np.asarray([[1, 0, 1, 0]], dtype=np.int8), storage=storage, metadata={reserved: "caller-value"}
        )
    assert not path.exists()


# ---------------------------------------------------------------------------
# Deduplication and append: one copy of each row
# ---------------------------------------------------------------------------


def test_direct_save_deduplicates_and_adds_to_caller_metadata(tmp_path: Path) -> None:
    path = tmp_path / "dedup-metadata.cw.npz"
    vectors = np.asarray([[1, 0, 1, 0], [0, 1, 1, 0], [1, 0, 1, 0]], dtype=np.int16)
    original = vectors.copy()
    caller_metadata = {"duplicate_rows_removed": 4, "source": "unit"}
    meta = codeword_store.save_low_weight_codewords(path, vectors, storage="packed", metadata=caller_metadata)
    loaded_meta, loaded = codeword_store.load_low_weight_codewords(path)
    assert np.array_equal(vectors, original)
    assert np.array_equal(loaded, original[:2])
    assert meta["duplicate_rows_removed"] == loaded_meta["duplicate_rows_removed"] == 5
    assert loaded_meta["source"] == "unit"
    assert caller_metadata == {"duplicate_rows_removed": 4, "source": "unit"}


def test_metadata_only_store_reports_the_canonical_row_count(tmp_path: Path) -> None:
    path = tmp_path / "metadata-only.cw.npz"
    a, b = np.asarray([1, 0, 1, 0], dtype=np.int8), np.asarray([0, 1, 1, 0], dtype=np.int8)
    payload: dict[str, object] = {"method": "unit"}
    low_weight_feed._save_codeword_output_metadata_only(
        payload, np.vstack([a, a, b]), path=path, storage="packed", append=False
    )
    metadata, loaded = codeword_store.load_low_weight_codewords(path)
    assert payload["codeword_output_rows"] == metadata["rows"] == loaded.shape[0] == 2
    assert payload["duplicate_rows_removed"] == metadata["duplicate_rows_removed"] == 1
    assert np.array_equal(loaded, np.vstack([a, b]))


def test_append_low_weight_codewords_merges_and_deduplicates(tmp_path: Path) -> None:
    path = tmp_path / "rows.cw.npz"
    codeword_store.save_low_weight_codewords(path, np.asarray([[1, 0, 1, 0], [0, 1, 1, 0]]), storage="packed")
    second = np.asarray([[0, 1, 1, 0], [1, 1, 0, 0]], dtype=np.int8)
    meta, merged = codeword_store.append_low_weight_codewords(path, second, storage="packed")
    loaded_meta, loaded = codeword_store.load_low_weight_codewords(path)
    expected = np.asarray([[1, 0, 1, 0], [0, 1, 1, 0], [1, 1, 0, 0]], dtype=np.int8)
    assert np.array_equal(merged, expected) and np.array_equal(loaded, expected)
    assert meta["rows"] == loaded_meta["rows"] == 3
    assert meta["duplicate_rows_removed"] == 1


@pytest.mark.parametrize("metric", ["hamming", "block-support", None])
def test_append_payload_restates_headline_and_auxiliary_metrics(tmp_path: Path, metric: str | None) -> None:
    path = tmp_path / "append-metric.cw.npz"
    # Block-major [X|Z]: Y has Hamming weight 2 and support weight 1.
    codeword_store.save_low_weight_codewords(path, np.asarray([[1, 0, 1, 0]], dtype=np.int8))
    payload = {"tb": 2, "completion_exact": False, "css_split": {"global_prefix_complete": True}}
    if metric is not None:
        payload["resolved_weight_metric"] = payload["headline_weight_metric"] = metric
    meta, rows = codeword_store.append_low_weight_codewords(
        path, np.asarray([[0, 1, 0, 0]], dtype=np.int8), payload=payload
    )
    stored = meta["payload"]
    assert stored["weight_counts"] == ({"1": 1, "2": 1} if metric == "hamming" else {"1": 2})
    assert stored["retained_weight_classes"] == ([1, 2] if metric == "hamming" else [1])
    for key in ("resolved_weight_metric", "headline_weight_metric", "weight_count_metric"):
        assert stored[key] == (metric or "block-support")
    assert stored["tb_weight_counts"] == {"1": 2}
    assert stored["hamming_weight_counts"] == meta["weight_counts"] == {"1": 1, "2": 1}
    assert stored["css_split"]["global_pauli_classes"] == {"1": 2}
    assert stored["completion_exact"] is False
    loaded_meta, loaded_rows = codeword_store.load_low_weight_codewords(path)
    assert loaded_meta["payload"] == stored
    np.testing.assert_array_equal(loaded_rows, rows)


@pytest.mark.parametrize("method", LOW_WEIGHT_METHOD_CHOICES)
def test_generation_saves_the_returned_rows_and_appends_a_prior_store(tmp_path: Path, method: str) -> None:
    matrix = np.asarray([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=np.int8)
    common = dict(low_weight_method=method, threads=1, low_weight_class_count=0)
    if method not in ("bz", "count"):  # bz and count certify their classes and take no sampling budget
        common.update(trials=8, stab_trials=1, stab_target=1, max_vectors=0)
    store = tmp_path / f"{method}.cw.npz"
    payload, vectors = af.find_low_weight_codewords(matrix, **common, store_out=store)
    meta, loaded = codeword_store.load_low_weight_codewords(store)
    assert payload["codeword_output_rows"] == int(meta["rows"]) == int(loaded.shape[0])
    assert np.array_equal(loaded, vectors)

    prior = tmp_path / f"{method}-prior.cw.npz"
    stored_row = np.asarray([1, 0, 1, 0], dtype=np.int8)
    codeword_store.save_low_weight_codewords(prior, stored_row[None, :], storage="packed")
    append = {"store_append": True, "store_format": "packed"}
    payload, vectors = af.find_low_weight_codewords(
        matrix, **common, store_in=prior, store_out=prior, engine_options=append
    )
    _meta, loaded = codeword_store.load_low_weight_codewords(prior)
    assert payload["codeword_input_rows"] == 1
    assert payload["codeword_output_rows"] == int(vectors.shape[0])
    assert _contains_row(vectors, stored_row) and _contains_row(loaded, stored_row)
    assert all(_contains_row(loaded, row) for row in vectors)


@pytest.mark.parametrize("method", [method for method in LOW_WEIGHT_METHOD_CHOICES if method not in ("bz", "count")])
def test_store_only_run_streams_the_native_frontier_without_python_merge(tmp_path: Path, method: str) -> None:
    store = tmp_path / f"{method}-store-only.cw.npz"
    matrix = np.asarray([[1, 1, 0, 0, 1, 0], [0, 1, 1, 0, 0, 1], [1, 0, 0, 1, 1, 0]], dtype=np.int8)
    kwargs = dict(trials=64, stab_trials=8, stab_target=4, threads=1, max_vectors=0, max_exhaustive_rows=0)
    payload = af.find_low_weight_codewords(
        matrix, store_out=store, low_weight_method=method, engine_options={"store_only": True}, **kwargs
    )[0]
    meta, rows = codeword_store.load_low_weight_codewords(store)
    assert payload["codeword_store_only"] is True
    assert payload["codeword_output_native_direct"] is True
    assert payload["codeword_output_rows"] == int(meta["rows"]) == int(rows.shape[0])
    assert payload["weight_counts"] == meta["weight_counts"]
    assert meta["storage"] == "packed"
    if method == "stern":
        assert payload["codeword_store_only_scope"] == "native-helper-frontier"
    else:
        assert payload["low_weight_result_transport"] == "native-store"


@pytest.mark.parametrize("method", ["bz", "count"])
def test_store_only_refuses_the_certifying_methods(tmp_path: Path, method: str) -> None:
    matrix = np.asarray([[1, 1, 0, 0, 1, 0], [0, 1, 1, 0, 0, 1]], dtype=np.int8)
    with pytest.raises(ValueError, match="certificate check"):
        af.find_low_weight_codewords(
            matrix,
            store_out=tmp_path / f"{method}.cw.npz",
            low_weight_method=method,
            engine_options={"store_only": True},
        )


@pytest.mark.parametrize("method", ["none", "Stern", "random_ge"])
def test_store_only_refuses_a_method_outside_the_public_vocabulary(tmp_path: Path, method: str) -> None:
    """The two tests above split the public methods; anything else fails the shared validation first."""
    assert method not in LOW_WEIGHT_METHOD_CHOICES
    matrix = np.asarray([[1, 1, 0, 0, 1, 0], [0, 1, 1, 0, 0, 1]], dtype=np.int8)
    with pytest.raises(ValueError, match="choose one of: random-ge, stern, bz, count"):
        af.find_low_weight_codewords(
            matrix,
            store_out=tmp_path / "unknown.cw.npz",
            low_weight_method=method,
            engine_options={"store_only": True},
        )
    assert not (tmp_path / "unknown.cw.npz").exists()


def test_store_only_stern_below_the_threshold_writes_the_shared_enumeration(tmp_path: Path) -> None:
    matrix = np.asarray([[1, 1, 0, 0, 1, 0], [0, 1, 1, 0, 0, 1], [1, 0, 0, 1, 1, 0]], dtype=np.int8)
    rows, modes = {}, {}
    for method in ("stern", "random-ge"):
        store = tmp_path / f"{method}.cw.npz"
        payload = af.find_low_weight_codewords(
            matrix, store_out=store, low_weight_method=method, engine_options={"store_only": True}, threads=1
        )[0]
        assert payload["completion_exact"] is True
        modes[method] = payload["native_lw_mode"]
        rows[method] = codeword_store.load_low_weight_codewords(store)[1]
    assert modes["stern"] == "exhaustive"
    np.testing.assert_array_equal(rows["stern"], rows["random-ge"])


# ---------------------------------------------------------------------------
# What a consumer may claim from a store
# ---------------------------------------------------------------------------


_SUPPLIED = "stabilizer_of_supplied_invariant_rows"


@pytest.mark.parametrize(
    ("n", "stored", "store_only", "weights", "spans", "scope", "full"),
    [
        # Supplied rows are an external feed and certify nothing.
        (4, [[1, 1, 0, 0], [1, 0, 1, 0]], False, False, None, _SUPPLIED, False),
        # A raw native store-only frontier spans the rank but is not a completed class.
        (3, np.eye(3, dtype=int).tolist(), True, False, True, _SUPPLIED, False),
        # Completed and spanning: a full-group candidate.
        (3, [[1, 0, 0]], False, None, None, "complete_code_automorphism_candidate", True),
        # Completed but not spanning: invariant-only.
        (3, [[1, 1, 1]], False, [3], False, "stabilizer_of_completed_invariant_rows", False),
    ],
    ids=("supplied", "raw-native-store", "completed-spanning", "completed-nonspanning"),
)
def test_find_automorphisms_scopes_codeword_input_by_store_provenance(
    monkeypatch, tmp_path, n, stored, store_only, weights, spans, scope, full
) -> None:
    matrix = np.eye(n, dtype=np.int8)
    store = tmp_path / "in.cw.npz"
    flags = ("", "_no_completion", "_no_python_completion")
    store_payload = {f"codeword_store_only{flag}": True for flag in flags} if store_only else None
    codeword_store.save_low_weight_codewords(
        store, np.asarray(stored, dtype=np.int8), storage="packed", payload=store_payload
    )
    completed = weights is not False
    expected = {"desauto_invariant_rows_complete": completed, "desauto_result_scope": scope}
    expected["complete_code_automorphism_result"] = full
    if spans is not None:
        expected["desauto_invariant_rows_span_input_rank"] = spans
    if completed:
        expected["desauto_invariant_rows_scope"] = "completed_hamming_weight_classes"
        stored_weights = sorted({int(sum(row)) for row in stored}) if weights is None else weights
        store = completed_class_store(tmp_path / "done.cw.npz", matrix, stored_weights)
    captured: dict[str, object] = {}

    def fake_native(*_args, **kwargs):
        captured["argv"] = list(kwargs["argv"])
        return {
            "status": "ok",
            "order": str(math.factorial(n)),
            "generators": [[1, 0, *range(2, n)], [*range(1, n), 0]],
            "generator_count": 2,
            "rows_v": int(kwargs["vectors_bin"].shape[0]),
            "effective_threads": 1,
            "generators_truncated": False,
        }

    monkeypatch.setattr(native_runtime, "_automorphism_native_extension_available", lambda: True)
    monkeypatch.setattr(native_runtime, "resolve_working_desauto_path", lambda *_a, **_k: ("/bin/true", "mock"))
    monkeypatch.setattr(_transport, "run_native_automorphisms_nanobind", fake_native)
    unvalidated = not store_only and not completed
    payload = af.find_automorphisms(
        matrix,
        backend="desauto",
        desauto_path="/bin/true",
        threads=1,
        store_in=store,
        engine_options={"store_validate": False} if unvalidated else None,
        timeout_sec=None,  # the mocked in-process transport runs only without a deadline
    )
    argv = captured["argv"]
    assert argv[argv.index("--lw-mode") + 1] == "external"
    assert payload["low_weight_used"] is False
    assert payload["desauto_invariant_rows_source"] == "codeword-input"
    assert {key: payload[key] for key in expected} == expected


def test_store_provenance_rejects_truthy_exactness_lookalikes(tmp_path: Path) -> None:
    """Persisted string/integer fields cannot certify a consumer's invariant feed."""
    hostile = {
        "completion_exact": "true",
        "desauto_invariant_rows_complete": 1,
        "desauto_invariant_rows_span_input_rank": "yes",
        "tripled_rows_certified": np.int64(1),
        "tripled_hamming_equals_twice_pauli": [True],
        "low_weight_class_complete": True,
    }
    payload: dict[str, object] = {}
    low_weight_feed._attach_codeword_input_payload(
        payload, path=tmp_path / "hostile.cw.npz", meta={"payload": hostile}, rows=0
    )
    provenance = payload.get("codeword_input_provenance", {})
    assert isinstance(provenance, dict)
    assert not set(hostile).intersection(provenance)


def _write_native_store(tmp_path: Path, name: str, **extra: object) -> tuple[dict[str, object], dict[str, object]]:
    output = tmp_path / f"{name}.cw.npz"
    options: dict[str, object] = {"trials": 200_000, "stab_trials": 64, "stab_target": 64, **extra}
    run_payload = af.find_low_weight_codewords(
        (np.random.default_rng(11).random((24, 160)) < 0.4).astype(np.int8),
        store_out=str(output),
        low_weight_method="stern",
        threads=1,
        seed=5,
        max_exhaustive_rows=0,
        max_vectors=0,
        low_weight_class_count=1,
        tmp_dir=str(tmp_path),
        engine_options={"store_only": True},
        **options,
    )[0]
    meta, _rows = codeword_store.load_low_weight_codewords(output)
    return dict(run_payload), meta["payload"]


@pytest.mark.medium
def test_native_store_records_how_the_run_ended_and_the_consumer_reads_it(tmp_path: Path) -> None:
    """`status: ok` is about the WRITE; the store must still say whether the search was cut off."""
    complete_run, complete_store = _write_native_store(
        tmp_path, "complete", low_weight_timeout_sec=0.0, timeout_sec=None
    )
    # A stability target the run cannot reach: the cutoff ends it after some rows were kept.
    timed_out_run, timed_out_store = _write_native_store(
        tmp_path, "timeout", low_weight_timeout_sec=0.05, stab_target=10**6
    )
    assert complete_run["low_weight_stop_reason"] == "stability-target"
    assert timed_out_run["low_weight_stop_reason"] == "timeout"
    assert complete_store["status"] == timed_out_store["status"] == "ok"
    assert complete_store["low_weight_stop_reason"] == "stability-target"
    assert "low_weight_timeout_status" not in complete_store
    assert "low_weight_class_complete" not in complete_store
    assert timed_out_store["low_weight_stop_reason"] == "timeout"
    assert timed_out_store["low_weight_timeout_status"] == "search-cutoff"
    assert timed_out_store["low_weight_class_complete"] is False

    payload = af.find_automorphisms(
        (np.random.default_rng(11).random((24, 160)) < 0.4).astype(np.int8),
        backend="none",
        threads=1,
        store_in=str(tmp_path / "timeout.cw.npz"),
        tmp_dir=str(tmp_path),
        engine_options={"store_validate": False},
    )
    provenance = payload["codeword_input_provenance"]
    assert provenance["low_weight_stop_reason"] == "timeout"
    assert provenance["low_weight_timeout_status"] == "search-cutoff"
    assert provenance["low_weight_class_complete"] is False


def test_tb2_store_is_refused_by_tb1_consumers(tmp_path: Path) -> None:
    """A tb=2 store is not silently read as tb=1; unvalidated loads warn."""
    matrix = np.asarray([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int8)
    store = tmp_path / "tb2.cw.npz"
    payload, _rows = af.find_low_weight_codewords(
        matrix, low_weight_method="random-ge", trials=50, tb=2, store_out=store, tmp_dir=str(tmp_path)
    )
    assert int(payload.get("tb", 0)) == 2
    common = dict(threads=1, tb=1, store_in=store, tmp_dir=str(tmp_path))
    with pytest.raises(ValueError, match="written with tb=2"):
        af.find_automorphisms(matrix, backend="none", **common)
    with pytest.raises(ValueError, match="written with tb=2"):
        af.find_low_weight_codewords(matrix, trials=32, **common)
    with pytest.warns(RuntimeWarning, match="written with tb=2"):
        downgraded = af.find_automorphisms(matrix, backend="none", **common, engine_options={"store_validate": False})
    assert downgraded["codeword_input_rows"] >= 1


def test_codeword_input_rowspace_validation_rejects_mismatched_store(tmp_path: Path) -> None:
    """A store written for a different 7-column code must not load silently."""
    alien_store = tmp_path / "alien.cw.npz"
    codeword_store.save_low_weight_codewords(alien_store, np.eye(7, dtype=np.int8)[:3], storage="packed")
    common = dict(threads=1, store_in=alien_store, tmp_dir=str(tmp_path))
    with pytest.raises(ValueError, match=r"3 row\(s\) outside the GF\(2\) rowspace") as excinfo:
        af.find_automorphisms(_H74, backend="none", **common)
    assert str(alien_store) in str(excinfo.value)
    with pytest.raises(ValueError, match=r"outside the GF\(2\) rowspace"):
        af.find_low_weight_codewords(_H74, trials=32, **common)
    # Skipping the load check does not admit non-codewords as store rows.
    with pytest.raises(ValueError, match=r"3 row\(s\) outside the code's GF\(2\) rowspace"):
        af.find_automorphisms(_H74, backend="none", **common, engine_options={"store_validate": False})


def test_hamming74_wrong_order_hazard_cannot_bypass_exact_boundary(tmp_path: Path) -> None:
    """`store_validate=False` cannot bypass the original-rowspace proof required before desauto."""
    if not _desauto_binary_available():
        pytest.skip("desauto binary unavailable")
    assert str(af.find_automorphisms(_H74, backend="desauto", threads=1, tmp_dir=str(tmp_path))["order"]) == "168"
    alien_store = tmp_path / "alien.cw.npz"
    codeword_store.save_low_weight_codewords(alien_store, np.eye(7, dtype=np.int8)[:3], storage="packed")
    common = dict(backend="desauto", threads=1, store_in=alien_store, tmp_dir=str(tmp_path))
    with pytest.raises(ValueError, match=r"outside the GF\(2\) rowspace"):
        af.find_automorphisms(_H74, **common)
    with pytest.raises(ValueError, match=r"outside the code's GF\(2\) rowspace"):
        af.find_automorphisms(_H74, **common, engine_options={"store_validate": False})


def test_filter_codeword_store_classes_is_class_atomic() -> None:
    """The store class filter keeps whole positive-weight classes; weight-0 rows survive."""
    rows = _H74_CODEWORDS
    assert _histogram(rows) == {3: 7, 4: 7, 7: 1}
    unchanged, retained = low_weight_feed._filter_codeword_store_classes(rows, class_count=0)
    assert retained is None and np.array_equal(unchanged, rows)
    for count, classes in ((1, [3]), (2, [3, 4]), (9, [3, 4, 7])):
        kept, retained = low_weight_feed._filter_codeword_store_classes(rows, class_count=count)
        assert retained == classes
        assert _histogram(kept) == {w: n for w, n in {3: 7, 4: 7, 7: 1}.items() if w in classes}
    with_zero = np.asarray([[0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0]], dtype=np.int8)
    filtered, retained = low_weight_feed._filter_codeword_store_classes(with_zero, class_count=1)
    assert retained == [2] and _histogram(filtered) == {0: 1, 2: 1}


@pytest.mark.parametrize("backend", ["none", "desauto"])
def test_find_automorphisms_store_class_count_keeps_the_whole_lowest_class(tmp_path: Path, backend: str) -> None:
    """On Hamming(7,4) the weight-3 class spans the code: order 168 either way."""
    if backend == "desauto" and not _desauto_binary_available():
        pytest.skip("desauto binary unavailable")
    store = tmp_path / "hamming-all-classes.cw.npz"
    codeword_store.save_low_weight_codewords(store, _H74_CODEWORDS, storage="packed")
    common = dict(backend=backend, threads=1, store_in=store, tmp_dir=str(tmp_path))
    full = af.find_automorphisms(_H74, **common)
    lowest = af.find_automorphisms(_H74, **common, engine_options={"store_class_count": 1})
    assert full["codeword_input_rows"] == lowest["codeword_input_rows"] == 15
    assert "codeword_input_retained_classes" not in full
    assert lowest["codeword_input_retained_classes"] == [3]
    # 7 is the full weight-3 class; a partial class would report fewer.
    assert lowest["codeword_input_rows_after_class_filter"] == 7
    if backend == "desauto":
        assert str(full["order"]) == str(lowest["order"]) == "168"


# ---------------------------------------------------------------------------
# Weight enumerator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("generator", "expected"),
    [(_H74, {"0": 1, "3": 7, "4": 7, "7": 1}), (None, {"0": 1, "8": 759, "12": 2576, "16": 759, "24": 1})],
    ids=["hamming-7-4", "golay-24"],
)
def test_compute_weight_enumerator_matches_known_references(generator: np.ndarray | None, expected: dict) -> None:
    report = compute_weight_enumerator(_GOLAY if generator is None else generator)
    assert report["weight_counts"] == expected
    assert report["exact"] is True
    if generator is not None:
        assert report["rank"] == 4 and report["codewords"] == 16
        assert report["polynomial"].startswith("x^7 + 7x^4y^3")


def test_compute_weight_enumerator_streams_without_dense_materialization(monkeypatch) -> None:
    from autkit.automorphism import binary_code_helpers

    def forbidden_materializer(_basis: np.ndarray) -> np.ndarray:
        raise AssertionError("dense codeword materializer must not run")

    monkeypatch.setattr(binary_code_helpers, "enumerate_binary_codewords", forbidden_materializer)
    report = compute_weight_enumerator(np.eye(8, 40, dtype=np.int8), memory_budget_mb=1)
    assert report["exact"] is True
    assert report["enumeration_mode"] == "streaming"
    assert int(report["enumeration_working_bytes"]) <= 1 << 20
    assert report["weight_counts"] == {str(weight): int(math.comb(8, weight)) for weight in range(9)}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_rank": -1}, "max_rank"),
        ({"memory_budget_mb": -1}, "memory_budget_mb"),
        ({"max_rank": True}, "max_rank"),
        ({"tb": 1.5}, "tb"),
        ({"exact_max_states": "1"}, "exact_max_states"),
        ({"low_weight_timeout_sec": np.bool_(False)}, "low_weight_timeout_sec"),
        ({"low_weight_timeout_sec": float("nan")}, "low_weight_timeout_sec"),
        ({"low_weight_timeout_sec": -0.1}, "low_weight_timeout_sec"),
    ],
)
def test_compute_weight_enumerator_rejects_invalid_controls(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        compute_weight_enumerator(np.eye(2, dtype=np.int8), **kwargs)


def test_compute_weight_enumerator_rank_gate_and_blocks() -> None:
    with pytest.raises(ValueError, match="max_rank"):
        compute_weight_enumerator(np.random.default_rng(5).integers(0, 2, (30, 64)).astype(np.int8), max_rank=8)
    report = compute_weight_enumerator(np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.int8), tb=2)
    assert "block_weight_counts" in report
    assert report["weight_counts"]["0"] == 1


def test_compute_weight_enumerator_tb3_keeps_hamming_weight_contract(monkeypatch) -> None:
    from autkit.quantum.pauli_tableau import aut_encode_qpcm

    matrix = aut_encode_qpcm(np.asarray([[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]], dtype=np.int8))
    rows = np.vstack([matrix, matrix[0] ^ matrix[1]])

    def fake_generate(_matrix: np.ndarray, **_kwargs: object):
        return {"weight_counts": {"4": 3}, "retained_weight_classes": [4], "low_weight_stop_reason": "test"}, rows

    monkeypatch.setattr(generation_pipeline, "_generate_low_weight_codewords_impl", fake_generate)
    report = compute_weight_enumerator(matrix, method="random-ge", tb=3, low_weight_class_count=1)
    assert report["weight_counts"] == {"8": 3}
    assert report["block_weight_counts"] == {"4": 3}


@pytest.mark.parametrize("method", ["random-ge", "stern"])
def test_compute_weight_enumerator_min_class_exact_for_every_method(method: str) -> None:
    """cc=1 must reproduce the exact Golay A_8 = 759 for every lw method."""
    knobs = dict(low_weight_class_count=1, trials=20000, stab_trials=20, stab_target=128, threads=2, seed=7)
    report = compute_weight_enumerator(_GOLAY, method=method, **knobs)
    assert report["weight_counts"].get("8") == 759, report["weight_counts"]
    assert report["exact"] is False


@pytest.mark.slow
def test_compute_weight_enumerator_two_classes_and_supplement_contract(monkeypatch) -> None:
    knobs = dict(low_weight_class_count=2, trials=200000, stab_trials=40, stab_target=1024, threads=0, seed=7)
    exact_two = {"8": 759, "12": 2576}
    assert compute_weight_enumerator(_GOLAY, method="random-ge", **knobs)["weight_counts"] == exact_two

    # Truncate Stern to its lightest class: the supplement contract is about an
    # engine returning fewer classes than asked for.
    original = generation_pipeline._generate_low_weight_codewords_impl

    def one_class_stern(matrix, **kwargs):
        payload, rows = original(matrix, **kwargs)
        if kwargs.get("low_weight_method") == "stern" and rows.size:
            weights = np.sum(rows, axis=1, dtype=np.int64)
            rows = rows[weights == int(weights.min())]
        return payload, rows

    monkeypatch.setattr(generation_pipeline, "_generate_low_weight_codewords_impl", one_class_stern)
    supplemented = compute_weight_enumerator(_GOLAY, method="stern", **knobs)
    assert supplemented["weight_counts"] == exact_two
    assert supplemented["supplemented_by_random_ge"] is True
    raw = compute_weight_enumerator(_GOLAY, method="stern", supplement=False, **knobs)
    assert set(raw["weight_counts"]) == {"8"}
    assert raw["supplemented_by_random_ge"] is False


# ---------------------------------------------------------------------------
# Native store capacity: bounded by the plan, evicting by class weight
# ---------------------------------------------------------------------------


def _lw(matrix: object, method: str = "stern", **kwargs: object) -> tuple[dict, np.ndarray]:
    """One deadline-free kernel search with only the trial budget bounding it (no rowspace enumeration)."""
    kwargs = {"threads": 1, "seed": 5, "max_exhaustive_rows": 0, **kwargs}
    return find_low_weight_codewords(
        np.asarray(matrix, dtype=np.int8), low_weight_method=method, low_weight_timeout_sec=0.0, **kwargs
    )


_GUARD2 = {"memory_budget_mb": 64, "engine_options": {"memory_guard_rows": 2}}


def test_stern_shard_merge_stops_at_the_hard_capacity_instead_of_throwing() -> None:
    # Every simplex codeword has weight 128: one class the guard cannot evict.
    for threads in (1, 4):
        payload, rows = _lw(hamming_parity(8), trials=100, threads=threads, **_GUARD2)
        assert payload["low_weight_stop_reason"] == "memory-budget"
        assert payload["stern_memory_capacity_reached"] is True
        assert rows.shape[0] > 0


def test_random_ge_eviction_deduplicates_first_and_refuses_heavier_incoming_classes() -> None:
    generator = [[1, 0, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]]
    for guard, weights in {2: [1, 2], 3: [1, 2, 3]}.items():
        options = {"memory_guard_rows": guard}
        _payload, rows = _lw(
            generator, "random-ge", trials=1, low_weight_class_count=3, engine_options=options, decompose=False
        )
        assert sorted(int(row.sum()) for row in rows) == weights


def test_stern_store_allocates_only_occupied_weight_classes() -> None:
    # One weight-100000 row must not build 100001 empty class buckets the
    # planner never charged: peak RSS growth stays within the plan.
    script = textwrap.dedent(
        """
        import resource, numpy as np
        from autkit import find_low_weight_codewords as f
        kwargs = dict(low_weight_method="stern", trials=1, threads=1, memory_budget_mb=8,
                      engine_options={"memory_guard_rows": 1})
        f(np.ones((1, 50000), dtype=np.int8), **kwargs)
        base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        payload, rows = f(np.ones((1, 100000), dtype=np.int8), **kwargs)
        grown = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - base
        scale = 1 if __import__("sys").platform == "darwin" else 1024
        print(rows.shape[0], grown * scale, payload["stern_memory_plan_total_bytes"])
        """
    )
    out = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, timeout=120)
    count, grown, planned = (int(value) for value in out.stdout.split())
    assert count == 1
    assert grown <= planned


def test_stern_cc_walk_keeps_a_total_trial_budget_across_threads() -> None:
    """Sixteen walks split the total budget, whatever `threads` and the host are."""
    walks = 16
    for threads in (1, 4):
        payload, _rows = _lw(hamming_parity(6), trials=20, threads=threads, low_weight_params={"geUpdate": "cc1"})
        assert int(payload["low_weight_trials_done"]) == 20
        assert int(payload["seed_count"]) == walks


def test_stern_rows_come_out_class_ordered_once_from_the_store() -> None:
    matrix = np.random.default_rng(3).integers(0, 2, size=(6, 24), dtype=np.int8)
    payload, rows = _lw(matrix, trials=40, seed=3, low_weight_class_count=2)
    weights = [int(row.sum()) for row in rows]
    assert weights == sorted(weights)
    assert sorted(set(weights)) == [int(w) for w in payload["retained_weight_classes"]]
    assert len({bytes(np.packbits(row)) for row in rows}) == len(weights)


def test_stern_guard_refuses_a_heavier_row_whatever_the_arrival_order() -> None:
    # The three weight-1 rows overflow a guard of 2 on their own; the native
    # store must refuse the weight-2 row in either order rather than keep a partial class.
    rows = [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 1]]
    for ordered in (rows, rows[3:] + rows[:3]):
        payload, _found = _lw(ordered, trials=1, low_weight_class_count=3, **_GUARD2)
        assert payload["native_weight_counts"] == {"1": 3}


def test_stern_guard_never_keeps_a_partial_heavier_class() -> None:
    for seed, threads in itertools.product(range(6), (1, 4)):
        payload, _found = _lw(_H74, trials=40, threads=threads, seed=seed, low_weight_class_count=2, **_GUARD2)
        counts = payload["native_weight_counts"]
        assert int(counts.get("4", 0)) in (0, 7), (seed, threads, counts)


@pytest.mark.parametrize("writer", ["traces", "desauto"])
def test_two_block_store_keeps_its_complete_classes_on_every_reader(writer: str, tmp_path: Path) -> None:
    """A store of complete block-support classes is proven again on reload against the code's histogram."""
    from _code_fixtures import steane

    import autkit

    hx, hz = steane()
    code = {"hx": hx, "hz": hz}
    store = tmp_path / "steane.store"
    written = autkit.find_code_automorphisms(
        code, kind="css", search_encoding="two_block", backend=writer, store_out=str(store), threads=1
    )
    assert written["raw"]["two_block_group_complete"] is True
    for reader in ("desauto", "traces", "nauty"):
        read = autkit.find_code_automorphisms(
            code, kind="css", search_encoding="two_block", backend=reader, store_in=str(store), threads=1
        )
        assert read["automorphisms"]["order"] == "336"
        assert read["automorphisms"]["certificate"]["invariant_rows_complete"] is True
        assert read["raw"]["two_block_group_complete"] is True


def test_dedup_compacts_owned_rows_in_place_across_chunks(monkeypatch) -> None:
    """Owned rows keep their first occurrences in order, in place, whatever the chunk size."""
    rng = np.random.default_rng(11)
    base = (rng.random((300, 37)) < 0.3).astype(np.uint8)
    rows = np.concatenate([base, base[rng.integers(0, 300, 200)], base[:50]])
    _, first = np.unique(rows, axis=0, return_index=True)
    expected = rows[np.sort(first)]
    monkeypatch.setattr(codeword_store, "_DECODE_CHUNK_BYTES", 37 * 7)  # several chunks, a short last one
    owned = rows.copy()
    merged, duplicates = codeword_store._dedup_normalized_rows_preserve_order(owned)
    assert merged is owned
    np.testing.assert_array_equal(merged, expected)
    assert duplicates == rows.shape[0] - expected.shape[0]
    counts = codeword_store._hamming_weight_counts(merged)
    weights = merged.sum(axis=1).tolist()
    assert list(counts) == [str(w) for w in dict.fromkeys(weights)]
    assert counts == {str(w): weights.count(w) for w in set(weights)}
