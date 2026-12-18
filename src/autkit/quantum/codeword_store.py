"""Persistent low-weight codeword store helpers.

The store format is a versioned `.npz` archive.  It is built
from plain NumPy arrays so it stays easy to inspect, losslessly compressed,
and independent of optional packages such as SciPy.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..automorphism.binary_code_helpers import has_novel_nonzero_rows, packed_row_first_occurrence_indices
from ..matrix_io import as_bin_matrix, coerce_binary_matrix

if TYPE_CHECKING:
    from ..types import MatrixInput, StoreStorage

CODEWORD_STORE_VERSION = 1
CODEWORD_STORE_FORMAT = "autkit.low_weight_codewords"
_STORAGE_CHOICES = frozenset({"auto", "packed", "sparse", "dense"})
_ENCODED_STORAGE_CHOICES = frozenset({"packed", "sparse", "dense"})
_DECODE_CHUNK_BYTES = 1 << 20
_RESERVED_METADATA_KEYS = frozenset(
    {
        "bitorder",
        "bytes",
        "cols",
        "compression",
        "dtype",
        "format",
        "path",
        "payload",
        "rows",
        "storage",
        "version",
        "weight_counts",
        "weight_count_metric",
    }
)


def _clear_nested_exactness_claims(value: object) -> object:
    """Copy a disclosure tree while clearing exact/complete boolean claims."""
    if isinstance(value, dict):
        out: dict[str, object] = {}
        for key, item in value.items():
            if isinstance(item, bool) and (
                str(key) == "exact" or str(key).endswith("_exact") or str(key).endswith("_complete")
            ):
                out[str(key)] = False
            else:
                out[str(key)] = _clear_nested_exactness_claims(item)
        return out
    if isinstance(value, list):
        return [_clear_nested_exactness_claims(item) for item in value]
    return value


def _metric_counts_for_payload_rows(
    rows: np.ndarray,
    *,
    tb: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """Return the payload headline weights/counts for a merged row matrix."""
    if rows.shape[0] == 0:
        return np.asarray([], dtype=np.int64), {}
    tb_eff = max(1, int(tb))
    if tb_eff > 1 and int(rows.shape[1]) % tb_eff == 0:
        block_width = int(rows.shape[1]) // tb_eff
        weights = rows.reshape((int(rows.shape[0]), tb_eff, block_width)).any(axis=1).sum(axis=1, dtype=np.int64)
    else:
        weights = rows.sum(axis=1, dtype=np.int64)
    values, counts = np.unique(weights, return_counts=True)
    return weights, {
        str(int(weight)): int(count) for weight, count in zip(values.tolist(), counts.tolist(), strict=True)
    }


def _downgrade_appended_payload(
    payload: dict[str, Any],
    merged_rows: np.ndarray,
) -> dict[str, Any]:
    """Mark a merged-store payload as a best-effort union of its sources."""
    from ..low_weight.finalization import resolve_weight_metric

    out: dict[str, Any] = dict(payload)
    was_exact = bool(
        out.get("completion_exact", False)
        or out.get("desauto_invariant_rows_complete", False)
        or out.get("tripled_rows_certified", False)
    )
    out["completion_exact"] = False
    if was_exact:
        out["completion_exact_downgrade_reason"] = "store-append-merged-rows-outside-completed-enumeration"
    # The exactness claims above describe only the appending run's rows.  A
    # single novel row from another Hamming class makes the merged store
    # non-invariant and therefore unsafe to trust on a later Desauto run.
    out["desauto_invariant_rows_complete"] = False
    out["desauto_invariant_rows_span_input_rank"] = False
    out["desauto_invariant_rows_scope"] = "supplied_or_sampled_rows"
    out["complete_code_automorphism_result"] = False
    out["full_code_automorphism_certified"] = False
    out["tripled_rows_certified"] = False
    out["tripled_third_block_matches"] = False
    out["tripled_hamming_equals_twice_pauli"] = False
    out["tripled_completion_reused_for_hamming"] = False
    tb = int(out.get("tb", 1) or 1)
    metric = resolve_weight_metric(
        out.get("resolved_weight_metric", out.get("headline_weight_metric", out.get("weight_count_metric"))), tb
    )
    support_weights, support_counts = _metric_counts_for_payload_rows(merged_rows, tb=tb)
    support_classes = sorted(int(key) for key in support_counts if int(key) > 0)
    nonzero_support_counts = {str(weight): int(support_counts[str(weight)]) for weight in support_classes}
    hamming_weights, hamming_counts = _metric_counts_for_payload_rows(merged_rows, tb=1)
    hamming_classes = [int(weight) for weight in sorted(int(key) for key in hamming_counts) if int(weight) > 0]
    weights, counts = (hamming_weights, hamming_counts) if metric == "hamming" else (support_weights, support_counts)
    classes = sorted(int(key) for key in counts if int(key) > 0)
    out["rows_v"] = int(merged_rows.shape[0])
    out["cols"] = int(merged_rows.shape[1])
    out["min_weight"] = int(weights.min()) if weights.size else 0
    out["max_weight"] = int(weights.max()) if weights.size else 0
    out["weight_counts"] = dict(counts)
    out["weight_count_metric"] = metric
    out["resolved_weight_metric"] = metric
    out["headline_weight_metric"] = metric
    out["weight_classes_found"] = list(classes)
    out["retained_weight_classes"] = list(classes)
    out["tb_weight_counts"] = dict(support_counts)
    out["tb_weight_count_metric"] = "block-support" if tb > 1 else "hamming"
    out["tb_weight_classes_found"] = list(support_classes)
    if tb > 1:
        out["hamming_min_weight"] = int(hamming_weights.min()) if hamming_weights.size else 0
        out["hamming_max_weight"] = int(hamming_weights.max()) if hamming_weights.size else 0
        out["hamming_weight_counts"] = dict(hamming_counts)
    out["low_weight_output_rows"] = int(merged_rows.shape[0])
    out["low_weight_output_weight_counts"] = dict(hamming_counts)
    out["low_weight_output_weight_classes"] = list(hamming_classes)

    css_split = out.get("css_split")
    if isinstance(css_split, dict):
        css = _clear_nested_exactness_claims(css_split)
        assert isinstance(css, dict)
        # These counters describe the css-split generation run alone. This
        # remains well-defined for lc-css-split, whose generated rows are
        # assembled in the canonical axis frame before being inverse-mapped to
        # the stored frame.
        css["row_composition_scope"] = "css-split-generation-run"
        css["global_pauli_frontier_weight"] = max(support_classes) if support_classes else 0
        css["global_pauli_certified_through"] = 0
        css["global_pauli_classes"] = nonzero_support_counts
        css["global_prefix_complete"] = False
        css["side_prefix_complete_x"] = False
        css["side_prefix_complete_z"] = False
        css["pair_completion_exact"] = False
        css["delivered_class_count"] = int(len(support_classes))
        out["css_split"] = css
    return out


def save_low_weight_codewords(
    path: str | Path,
    vectors: MatrixInput,
    *,
    storage: StoreStorage = "auto",
    payload: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save distinct binary rows in a compressed `.cw.npz` codeword store.

    Args:
        path: Destination `.cw.npz` path (parent directories are created).
        vectors: Binary matrix (duplicate rows keep their first occurrence).
        storage: `"auto"` (smaller of `"packed"` and `"sparse"`), `"packed"`, `"sparse"` or `"dense"`.
        payload: Optional low-weight search payload stored in the header (`None` omits it).
        metadata: Optional JSON-serializable header fields (`None` adds none; core store keys are reserved).

    Returns:
        Store header metadata dictionary including `storage`, `bytes` and `path`.

    Raises:
        ValueError: `vectors`, `storage` or `metadata` is invalid.
    """
    validated = coerce_binary_matrix(vectors)
    arr, duplicates = _dedup_normalized_rows_preserve_order(validated.view(np.uint8))
    store_metadata = _metadata_with_added_duplicates(metadata, duplicates)
    return _save_canonical_low_weight_codewords(
        path,
        arr,
        storage=storage,
        payload=payload,
        metadata=store_metadata,
    )


def _save_canonical_low_weight_codewords(
    path: str | Path,
    arr: np.ndarray,
    *,
    storage: str,
    payload: dict[str, Any] | None,
    metadata: dict[str, Any],
) -> dict[str, object]:
    """Encode an owned, normalized, distinct row matrix without renormalizing it.

    Candidate codecs are staged as files one at a time.  In particular,
    `storage="auto"` holds at most one complete compressed archive in RAM,
    and an encoding failure cannot truncate an existing destination.
    """
    storage_norm = _normalize_storage(storage)
    candidate_storages = ("packed", "sparse") if storage_norm == "auto" else (storage_norm,)
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    candidates: list[tuple[str, Path, int, dict[str, object]]] = []
    with tempfile.TemporaryDirectory(prefix=f".{path_obj.name}.encode-", dir=path_obj.parent) as temporary:
        temporary_path = Path(temporary)
        for index, candidate in enumerate(candidate_storages):
            meta = _metadata_for_rows(arr, storage=candidate, payload=payload, metadata=metadata)
            candidate_path = temporary_path / f"candidate-{index}.npz"
            _write_archive_file(candidate_path, arr, storage=candidate, metadata=meta)
            candidates.append((candidate, candidate_path, int(candidate_path.stat().st_size), meta))
        chosen_storage, chosen_path, chosen_bytes, chosen_meta = min(candidates, key=lambda item: item[2])
        os.replace(chosen_path, path_obj)
    out = dict(chosen_meta)
    out["storage"] = chosen_storage
    out["bytes"] = chosen_bytes
    out["path"] = str(path_obj)
    return out


def _validated_sparse_arrays(
    indptr: object,
    indices: object,
    *,
    rows: int,
    cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate CSR boundaries and integer types before decoding."""
    rows_i = int(rows)
    cols_i = int(cols)
    if rows_i < 0 or cols_i < 0:
        raise ValueError("negative codeword store shape")
    indptr_raw = np.asarray(indptr)
    indices_raw = np.asarray(indices)
    if indptr_raw.ndim != 1 or indptr_raw.shape != (rows_i + 1,) or indptr_raw.dtype.kind not in "ui":
        raise ValueError("invalid sparse codeword indptr shape")
    if indices_raw.ndim != 1 or indices_raw.dtype.kind not in "ui":
        raise ValueError("invalid sparse codeword indices")
    indptr_arr = np.empty(indptr_raw.shape, dtype=np.uint64)
    indices_arr = np.empty(indices_raw.shape, dtype=np.uint64)
    for source, target in ((indptr_raw, indptr_arr), (indices_raw, indices_arr)):
        values_per_chunk = max(1, _DECODE_CHUNK_BYTES // int(target.dtype.itemsize))
        for start in range(0, int(source.size), values_per_chunk):
            stop = min(int(source.size), start + values_per_chunk)
            target[start:stop] = source[start:stop]
    if int(indptr_arr[0]) != 0 or int(indptr_arr[-1]) != int(indices_arr.size):
        raise ValueError("invalid sparse codeword index count")
    for start in range(0, int(indptr_arr.size) - 1, _DECODE_CHUNK_BYTES // 8):
        stop = min(int(indptr_arr.size) - 1, start + (_DECODE_CHUNK_BYTES // 8))
        if bool(np.any(indptr_arr[start:stop] > indptr_arr[start + 1 : stop + 1])):
            raise ValueError("sparse codeword indptr must be monotone")
    for start in range(0, int(indices_arr.size), _DECODE_CHUNK_BYTES // 8):
        stop = min(int(indices_arr.size), start + (_DECODE_CHUNK_BYTES // 8))
        if stop > start and int(indices_arr[start:stop].max()) >= cols_i:
            raise ValueError("sparse codeword index out of bounds")
    return indptr_arr, indices_arr


def _decode_dense(
    dense: object,
    *,
    rows: int,
    cols: int,
) -> np.ndarray:
    """Validate and normalize dense binary rows in bounded chunks."""
    raw = np.asarray(dense)
    if raw.shape != (int(rows), int(cols)) or raw.dtype.kind not in "bui":
        raise ValueError("invalid dense codeword shape")
    out = np.empty(raw.shape, dtype=np.int8, order="C")
    for start in range(0, int(raw.size), _DECODE_CHUNK_BYTES):
        stop = min(int(raw.size), start + _DECODE_CHUNK_BYTES)
        chunk = np.asarray(raw.flat[start:stop])
        if chunk.size and (int(chunk.min()) < 0 or int(chunk.max()) > 1):
            raise ValueError("dense codeword store contains non-binary values")
        out.flat[start:stop] = chunk
    return out


@dataclass(frozen=True)
class LoadedCodewordStore:
    """A codeword store already loaded by the caller: its path, metadata and rows.

    Passed where an engine takes a store path, so the store is read once and its
    completeness evidence travels with the rows (also after a layout lift).
    """

    path: str
    meta: Mapping[str, object]
    rows: np.ndarray

    def __fspath__(self) -> str:
        return self.path

    def __str__(self) -> str:
        return self.path


def load_low_weight_codewords(path: str | Path) -> tuple[dict[str, Any], np.ndarray]:
    """Load binary rows and header metadata from a `.cw.npz` codeword store.

    Args:
        path: Path to an AutKit `.cw.npz` archive.

    Returns:
        `(metadata, vectors)`, where `vectors` is a 2-D `int8` binary array.

    Raises:
        ValueError: The archive format, version or row encoding is invalid.
    """
    path_obj = Path(path)
    with np.load(path_obj, allow_pickle=False) as archive:
        if "metadata_json" not in archive:
            raise ValueError(f"{path_obj} is not an autkit low-weight codeword store")
        metadata = _json_array_to_dict(archive["metadata_json"])
        if metadata.get("format") != CODEWORD_STORE_FORMAT:
            raise ValueError(f"{path_obj} is not an autkit low-weight codeword store")
        version = int(metadata.get("version", 0) or 0)
        if version != CODEWORD_STORE_VERSION:
            raise ValueError(f"unsupported codeword store version {version}")
        storage = str(metadata.get("storage", "")).strip().lower()
        rows = int(metadata.get("rows", 0) or 0)
        cols = int(metadata.get("cols", 0) or 0)
        if storage == "packed":
            vectors = _decode_packed(archive["packed"], rows=rows, cols=cols)
        elif storage == "sparse":
            vectors = _decode_sparse(archive["indptr"], archive["indices"], rows=rows, cols=cols)
        elif storage == "dense":
            vectors = _decode_dense(archive["dense"], rows=rows, cols=cols)
        else:
            raise ValueError(f"unsupported codeword storage {storage!r}")
    metadata["bytes"] = int(path_obj.stat().st_size)
    metadata["path"] = str(path_obj)
    return metadata, vectors.astype(np.int8, copy=False)


def _header_int(metadata: dict[str, object], key: str) -> int:
    """Read one non-negative integer header field, or -1 when unusable."""
    try:
        return int(metadata.get(key, -1))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return -1


def low_weight_store_identity_mismatches(
    metadata: object,
    rows: object,
) -> list[str]:
    """Name every way a loaded store disagrees with its own recorded identity.

    The header this module writes is a complete description of the rows beside
    it: producer stamp and format version, shape, and the per-weight Hamming
    distribution of the exact rows written -- always over distinct rows, since
    the writer deduplicates before encoding. Recomputing that description from
    the decoded rows and comparing it is what lets a caller admit a store on
    its OWN record, without re-deriving every row against a rowspace.

    This is strictly a self-consistency proof. It establishes that these are
    the rows the recorded producer wrote and that transport did not alter their
    shape, count, distinctness, or weight distribution. It establishes nothing
    about which code they belong to, which is why the check that does --
    rowspace membership -- remains what an uncertified load runs.

    Returns the mismatches in a stable order; an empty list is the match.
    """
    if not isinstance(metadata, dict):
        return ["store metadata is not a header mapping"]
    mismatches: list[str] = []
    meta = metadata
    if meta.get("format") != CODEWORD_STORE_FORMAT:
        mismatches.append(f"format {meta.get('format')!r} is not {CODEWORD_STORE_FORMAT!r}")
    try:
        version = int(meta.get("version", 0) or 0)
    except (TypeError, ValueError):
        version = -1
    if version != CODEWORD_STORE_VERSION:
        mismatches.append(f"version {meta.get('version')!r} is not {CODEWORD_STORE_VERSION}")
    arr = np.asarray(rows)
    if arr.ndim != 2:
        mismatches.append("decoded rows are not a two-dimensional matrix")
        return mismatches
    stored_rows = _header_int(meta, "rows")
    stored_cols = _header_int(meta, "cols")
    if stored_rows != int(arr.shape[0]):
        mismatches.append(f"header rows {stored_rows} but decoded {int(arr.shape[0])}")
    if stored_cols != int(arr.shape[1]):
        mismatches.append(f"header cols {stored_cols} but decoded {int(arr.shape[1])}")
    metric = str(meta.get("weight_count_metric", "") or "")
    if metric != "hamming":
        mismatches.append(f"weight_count_metric {metric!r} is not 'hamming'")
    try:
        binary = coerce_binary_matrix(arr).view(np.uint8)
    except (TypeError, ValueError) as exc:
        # A store this writer produced always decodes to binary rows, so a
        # value outside {0, 1} is recorded as a mismatch.
        mismatches.append(f"decoded rows are not binary: {exc}")
        return mismatches
    recomputed = _hamming_weight_counts(binary)
    stored_counts = meta.get("weight_counts")
    if not isinstance(stored_counts, dict):
        mismatches.append("header states no weight_counts distribution")
    else:
        try:
            declared = {str(key): int(value) for key, value in stored_counts.items()}
        except (TypeError, ValueError):
            declared = {}
        if declared != recomputed:
            mismatches.append("recorded weight distribution does not describe the decoded rows")
    distinct, duplicates = _dedup_normalized_rows_preserve_order(binary)
    del distinct
    if duplicates:
        mismatches.append(f"decoded rows contain {int(duplicates)} duplicate row(s); this writer emits distinct rows")
    return mismatches


def append_low_weight_codewords(
    path: str | Path,
    vectors: MatrixInput,
    *,
    storage: StoreStorage = "auto",
    payload: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Append rows to an existing codeword store, preserving first occurrence.

    Duplicate rows are removed across the existing and newly supplied rows.
    The resulting archive is rewritten from the merged matrix. When `path`
    does not yet exist this behaves like `save_low_weight_codewords`.

    Args:
        path: `.cw.npz` store to extend in place. Created if missing.
        vectors: Binary rows to append. Values outside `{0, 1}` are rejected and rows must share
            the existing store's column count.
        storage: Storage codec for the rewritten archive (`packed`, `sparse`, `dense`, or
            `auto`); see `save_low_weight_codewords`.
        payload: Search payload to embed for traceability.
        metadata: JSON-serializable header metadata to merge.

    Returns:
        The written archive metadata and the merged, deduplicated row matrix.
    """
    path_obj = Path(path)
    new_rows = coerce_binary_matrix(vectors).view(np.uint8)
    previous_rows = np.zeros((0, int(new_rows.shape[1])), dtype=np.uint8)
    previous_meta: dict[str, object] = {}
    if path_obj.exists():
        previous_meta, previous_rows = load_low_weight_codewords(path_obj)
        previous_rows = previous_rows.view(np.uint8)
        if int(previous_rows.shape[1]) != int(new_rows.shape[1]):
            raise ValueError(
                f"codeword store column mismatch: {previous_rows.shape[1]} existing vs {new_rows.shape[1]} new"
            )
    previous_count = int(previous_rows.shape[0])
    appended_count = int(new_rows.shape[0])
    payload_was_exact = bool(
        payload
        and (
            payload.get("completion_exact", False)
            or payload.get("desauto_invariant_rows_complete", False)
            or payload.get("tripled_rows_certified", False)
        )
    )
    refresh_payload = bool(payload and previous_count and not payload_was_exact)
    if payload_was_exact and previous_count:
        # The persisted payload must describe the merged row set. Exactness
        # claims cover only the appending run's own enumerated classes, so
        # any novel previous-store row voids a blanket `completion_exact`.
        refresh_payload = has_novel_nonzero_rows(new_rows, previous_rows)
    # Build the sole dense union owner, then release the input owners before
    # packing/deduplication.  This avoids retaining old + new + concatenated
    # dense matrices while the packed exact-key array is live.
    if previous_count and appended_count:
        stacked_rows = np.concatenate((previous_rows, new_rows), axis=0)
    elif previous_count:
        stacked_rows = previous_rows
    else:
        stacked_rows = new_rows
    del previous_rows, new_rows
    merged, duplicates = _dedup_normalized_rows_preserve_order(stacked_rows)
    del stacked_rows
    if refresh_payload:
        assert payload is not None
        payload = _downgrade_appended_payload(dict(payload), merged)
    append_metadata: dict[str, Any] = dict(metadata or {})
    append_metadata.update(
        {
            "previous_rows": previous_count,
            "appended_rows": appended_count,
        }
    )
    if previous_meta:
        append_metadata["previous_storage"] = str(previous_meta.get("storage", ""))
    append_metadata = _metadata_with_added_duplicates(append_metadata, duplicates)
    meta = _save_canonical_low_weight_codewords(
        path_obj,
        merged,
        storage=storage,
        payload=payload,
        metadata=append_metadata,
    )
    meta["previous_rows"] = previous_count
    meta["appended_rows"] = appended_count
    meta["duplicate_rows_removed"] = int(append_metadata["duplicate_rows_removed"])
    return meta, merged.view(np.int8)


def merge_low_weight_codeword_rows(*matrices: object) -> tuple[np.ndarray, int]:
    """Union binary row matrices, preserving first occurrence order."""
    if not matrices:
        return np.zeros((0, 0), dtype=np.int8), 0
    arrays = [as_bin_matrix(matrix, dtype=np.int8) for matrix in matrices]
    cols = int(arrays[0].shape[1]) if arrays else 0
    for arr in arrays:
        if int(arr.shape[1]) != cols:
            raise ValueError("codeword row column count mismatch")
    return _dedup_normalized_rows_preserve_order(*arrays)


def _normalize_storage(storage: str) -> str:
    """Normalize and validate a storage choice, defaulting blanks to `auto`."""
    value = str(storage)
    if value not in _STORAGE_CHOICES:
        raise ValueError(f"unknown storage {storage!r}; choose one of: auto, packed, sparse, dense")
    return value


def _metadata_for_rows(
    arr: np.ndarray,
    *,
    storage: str,
    payload: dict[str, Any] | None,
    metadata: dict[str, Any] | None,
) -> dict[str, object]:
    """Build the store header (format, shape, per-weight counts) for one row matrix."""
    rows, cols = arr.shape
    return _metadata_for_shape_counts(
        rows=int(rows),
        cols=int(cols),
        storage=storage,
        weight_counts=_hamming_weight_counts(arr),
        payload=payload,
        metadata=metadata,
    )


def _metadata_for_shape_counts(
    *,
    rows: int,
    cols: int,
    storage: str,
    weight_counts: dict[str, int],
    payload: dict[str, Any] | None,
    metadata: dict[str, Any] | None,
) -> dict[str, object]:
    """Build one canonical header from a shape and already-counted weights."""
    custom_metadata = dict(metadata or {})
    reserved = sorted(_RESERVED_METADATA_KEYS.intersection(custom_metadata))
    if reserved:
        fields = ", ".join(reserved)
        raise ValueError(f"codeword store metadata cannot override reserved fields: {fields}")
    out: dict[str, object] = {
        "format": CODEWORD_STORE_FORMAT,
        "version": CODEWORD_STORE_VERSION,
        "storage": str(storage),
        "compression": "zip-deflate",
        "rows": int(rows),
        "cols": int(cols),
        "dtype": "uint8-binary",
        "bitorder": "little",
        "weight_counts": dict(weight_counts),
        "weight_count_metric": "hamming",
        "payload": dict(payload or {}),
    }
    out.update(custom_metadata)
    return out


def _write_archive_file(
    path: Path,
    arr: np.ndarray,
    *,
    storage: str,
    metadata: dict[str, object],
) -> None:
    """Write one archive candidate directly to disk without a complete byte blob."""
    with path.open("wb") as stream:
        _write_archive_stream(stream, arr, storage=storage, metadata=metadata)


def _write_archive_stream(
    stream: Any,
    arr: np.ndarray,
    *,
    storage: str,
    metadata: dict[str, object],
) -> None:
    """Encode one codeword archive to an already-owned binary stream."""
    storage_norm = str(storage)
    if storage_norm not in _ENCODED_STORAGE_CHOICES:
        raise ValueError(f"cannot encode storage {storage!r}")
    arrays: dict[str, object] = {
        "metadata_json": np.asarray(_json_dumps(metadata)),
    }
    if storage_norm == "packed":
        arrays["packed"] = _encode_packed(arr)
    elif storage_norm == "sparse":
        indptr, indices = _encode_sparse(arr)
        arrays["indptr"] = indptr
        arrays["indices"] = indices
    else:
        arrays["dense"] = arr.astype(np.uint8, copy=False)
    np.savez_compressed(stream, **arrays)


def _encode_packed(arr: np.ndarray) -> np.ndarray:
    """Bit-pack rows little-endian along the column axis."""
    if arr.shape[1] == 0:
        return np.zeros((int(arr.shape[0]), 0), dtype=np.uint8)
    return np.packbits(arr.astype(np.uint8, copy=False), axis=1, bitorder="little")


def _validated_packed_rows(packed: object, *, rows: int, cols: int) -> np.ndarray:
    """Validate the packed format before conversion, including empty shapes."""
    rows_i = int(rows)
    cols_i = int(cols)
    if rows_i < 0 or cols_i < 0:
        raise ValueError("negative codeword store shape")
    packed_arr = np.asarray(packed)
    expected_bytes = (cols_i + 7) // 8
    if packed_arr.dtype != np.dtype(np.uint8) or packed_arr.shape != (rows_i, expected_bytes):
        raise ValueError("invalid packed codeword shape")
    return packed_arr


def _decode_packed(packed: object, *, rows: int, cols: int) -> np.ndarray:
    """Unpack little-endian bit-packed rows back to a binary matrix."""
    packed_arr = _validated_packed_rows(packed, rows=rows, cols=cols)
    cols_i = int(cols)
    return np.unpackbits(packed_arr, axis=1, bitorder="little")[:, :cols_i].astype(np.int8, copy=False)


def _encode_sparse(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode rows as CSR-style `(indptr, indices)` set-bit coordinates."""
    nnz_by_row = np.sum(arr != 0, axis=1, dtype=np.int64)
    indptr = np.empty(int(arr.shape[0]) + 1, dtype=_smallest_unsigned_dtype(int(np.sum(nnz_by_row))))
    indptr[0] = 0
    if nnz_by_row.size:
        indptr[1:] = np.cumsum(nnz_by_row, dtype=np.uint64).astype(indptr.dtype, copy=False)
    coords = np.nonzero(arr)
    indices = np.asarray(coords[1], dtype=_smallest_unsigned_dtype(max(0, int(arr.shape[1]) - 1)))
    return indptr, indices


def _decode_sparse(indptr: object, indices: object, *, rows: int, cols: int) -> np.ndarray:
    """Rebuild a binary matrix from CSR-style `(indptr, indices)` coordinates."""
    rows_i = int(rows)
    cols_i = int(cols)
    indptr_arr, indices_arr = _validated_sparse_arrays(indptr, indices, rows=rows_i, cols=cols_i)
    out = np.zeros((rows_i, cols_i), dtype=np.int8)
    counts = np.diff(indptr_arr)
    if indices_arr.size:
        row_idx = np.repeat(np.arange(rows_i, dtype=np.int64), counts.astype(np.int64, copy=False))
        out[row_idx, indices_arr.astype(np.int64, copy=False)] = 1
    return out


def _smallest_unsigned_dtype(max_value: int) -> type[np.unsignedinteger[Any]]:
    """Return the narrowest unsigned NumPy dtype that can hold `max_value`."""
    value = max(0, int(max_value))
    if value <= np.iinfo(np.uint8).max:
        return np.uint8
    if value <= np.iinfo(np.uint16).max:
        return np.uint16
    if value <= np.iinfo(np.uint32).max:
        return np.uint32
    return np.uint64


def _hamming_weight_counts(arr: np.ndarray) -> dict[str, int]:
    """Count rows per Hamming weight, keyed in the order each weight first appears."""
    if int(arr.shape[0]) == 0:
        return {}
    weights = np.sum(arr, axis=1, dtype=np.int64)
    values, first, counts = np.unique(weights, return_index=True, return_counts=True)
    order = np.argsort(first, kind="stable")
    return {str(weight): count for weight, count in zip(values[order].tolist(), counts[order].tolist(), strict=True)}


def _dedup_normalized_rows_preserve_order(*arrays: np.ndarray) -> tuple[np.ndarray, int]:
    """Merge normalized row matrices without copying each source again."""
    if not arrays:
        return np.zeros((0, 0), dtype=np.int8), 0
    cols = int(arrays[0].shape[1])
    dtype = arrays[0].dtype
    for arr in arrays:
        if arr.ndim != 2:
            raise ValueError("matrix must be 2D")
        if int(arr.shape[1]) != cols:
            raise ValueError("codeword row column count mismatch")
        if arr.dtype != dtype:
            raise ValueError("normalized codeword rows must share one dtype")
    nonempty = [arr for arr in arrays if int(arr.shape[0])]
    if not nonempty:
        return arrays[0], 0
    stacked = nonempty[0] if len(nonempty) == 1 else np.concatenate(nonempty, axis=0)
    rows = int(stacked.shape[0])
    if rows == 0:
        return stacked, 0
    if cols == 0:
        # Every zero-width row is identical: keep the first occurrence only.
        return stacked[:1], rows - 1
    keep = np.sort(packed_row_first_occurrence_indices(np.packbits(stacked, axis=1, bitorder="little")))
    duplicates = rows - int(keep.size)
    if duplicates == 0:
        return stacked, 0
    if not bool(stacked.flags.owndata):
        return np.ascontiguousarray(stacked[keep]), duplicates
    # Kept indices never trail their write position, so copying them forward a
    # bounded chunk at a time overwrites only rows already read.
    chunk = max(1, _DECODE_CHUNK_BYTES // cols)
    for start in range(0, int(keep.size), chunk):
        indices = keep[start : start + chunk]
        stacked[start : start + indices.size] = stacked[indices]
    stacked.resize((int(keep.size), cols), refcheck=False)
    return stacked, duplicates


def _metadata_with_added_duplicates(
    metadata: dict[str, Any] | None,
    duplicates: int,
) -> dict[str, Any]:
    """Copy metadata and add this operation's removed duplicate count."""
    out = dict(metadata or {})
    previous_duplicates = int(out.get("duplicate_rows_removed", 0) or 0)
    out["duplicate_rows_removed"] = previous_duplicates + int(duplicates)
    return out


def _json_dumps(obj: object) -> str:
    """Serialize to compact, deterministic JSON (sorted keys, numpy-aware)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default)


def _json_default(obj: object) -> object:
    """JSON fallback encoder for numpy scalars/arrays and `Path` values."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _json_array_to_dict(value: object) -> dict[str, object]:
    """Decode a stored 0-d JSON string array back into a metadata dict."""
    raw = np.asarray(value).item()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    obj = json.loads(str(raw))
    if not isinstance(obj, dict):
        raise ValueError("codeword store metadata must be a JSON object")
    return dict(obj)


__all__ = [
    "CODEWORD_STORE_FORMAT",
    "CODEWORD_STORE_VERSION",
    "append_low_weight_codewords",
    "load_low_weight_codewords",
    "merge_low_weight_codeword_rows",
    "save_low_weight_codewords",
]
