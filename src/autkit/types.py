"""Type aliases for AutKit inputs and option vocabularies.

Result dictionaries are documented in `docs/guide.md`.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, TypeAlias, TypedDict

import numpy as np
import numpy.typing as npt


class SparseMatrix(Protocol):
    """Two-dimensional SciPy sparse matrix or array (extra `sparse`)."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    def toarray(self) -> np.ndarray: ...


MatrixInput: TypeAlias = npt.ArrayLike | SparseMatrix | str | os.PathLike[str]
"""Binary matrix as an array, nested 0/1 rows, SciPy sparse matrix, matrix file
path (`.npy`, `.mtx`, `.alist`, `.bmat`, text) or multi-line 0/1 text."""


class CssCode(TypedDict, total=False):
    """CSS code from `{"hx", "hz"}` (with optional `lx`, `lz`), `{"hx", "lx"}` or `{"hz", "lz"}`."""

    hx: MatrixInput
    hz: MatrixInput
    lx: MatrixInput
    lz: MatrixInput


class _StabilizerCodeRows(TypedDict):
    stabilizers: MatrixInput


class StabilizerCode(_StabilizerCodeRows, total=False):
    """Stabilizer code from `[X|Z]` symplectic rows (`2n` columns) and optional logicals."""

    lx: MatrixInput
    lz: MatrixInput


class LoadedCode(TypedDict, total=False):
    """Role-to-matrix dictionary returned by `autkit.load_code`, with `circuit` holding any `.stim` path."""

    h: np.ndarray
    g: np.ndarray
    hx: np.ndarray
    hz: np.ndarray
    lx: np.ndarray
    lz: np.ndarray
    s: np.ndarray
    circuit: Path


BinaryCodeInput: TypeAlias = MatrixInput | LoadedCode | Mapping[str, MatrixInput | Path]
"""Binary matrix, `autkit.load_code` dictionary or corpus path resolved to generator rows (`g`, `ker(h)` or `s`)."""

CodeInput: TypeAlias = (
    MatrixInput
    | CssCode
    | StabilizerCode
    | LoadedCode
    | Mapping[str, MatrixInput | Path]
    | tuple[MatrixInput, MatrixInput]
)
"""Code input: a matrix (requires `kind`), CSS or stabilizer dict,
`autkit.load_code` dict, corpus path or `(HX, HZ)` tuple."""

CircuitOp: TypeAlias = tuple[str, int] | tuple[str, int, int]
"""Single gate operation tuple such as `("h", 0)` or `("cx", 0, 1)`."""

CliffordGate: TypeAlias = str | CircuitOp | Sequence[CircuitOp] | Iterator[CircuitOp] | npt.ArrayLike
"""Logical Clifford as a standard name (`"H_0"`, `"CNOT_(0,1)"`), operation,
circuit in application order or `2k x 2k` symplectic matrix."""

CircuitPair: TypeAlias = tuple[Sequence[Sequence[object]], CliffordGate | None] | Mapping[str, Any]
"""Circuit generator as `(physical_ops, logical)` or `{"physical_ops",
"logical_ops"}` (logical `None` derives the action on a code)."""

Permutation: TypeAlias = Sequence[int] | npt.NDArray[np.integer]
"""Zero-based image permutation (`p[i]` is the image of `i`); gate rows'
`qubit_permutation` uses the inverse source convention."""

CodeKind: TypeAlias = Literal["auto", "classical", "css", "qpcm", "embedded"]
"Code model; `auto` infers classical, CSS or QPCM from structured input."

ExactBackend: TypeAlias = Literal["desauto", "traces", "nauty"]
"""Exact automorphism solver backend."""

LowWeightMethod: TypeAlias = Literal["random-ge", "stern", "bz", "count", "none"]
"Low-weight method; `bz` and `count` certify classes, and `none` uses defining or supplied rows."

LowWeightRepresentation: TypeAlias = Literal["tripled", "symplectic", "css-split", "lc-css-split"]
"""Quantum low-weight search representation (`tripled` by default)."""

SearchEncoding: TypeAlias = Literal["qpcm", "two_block", "qubit_permutation"]
"""Quantum symmetry action: local Cliffords (`qpcm`), X/Z exchanges (`two_block`) or qubit permutations."""

CompletionMode: TypeAlias = Literal["auto-small", "off", "required"]
"Class-completion policy: attempt within rank/work budgets, skip, or require proof."

StoreStorage: TypeAlias = Literal["auto", "packed", "sparse", "dense"]
"""Row encoding inside a `.cw.npz` codeword store."""

Validation: TypeAlias = Literal["certified", "trusted-store"]
"""Rowspace validation mode for produced and loaded codewords."""

SearchMethod: TypeAlias = Literal["random-ge", "stern", "bz", "count"]
"""Low-weight search method accepted by `autkit.find_low_weight_codewords`."""

Diagnostics: TypeAlias = Literal["minimal", "summary", "full"]
"""Detail level of auxiliary weight distributions in low-weight payloads."""

GateFamily: TypeAlias = Literal[
    "auto",
    "all",
    "swap-transversal",
    "fold",
    "diagonal",
    "transversal-clifford",
    "two-block-cx",
    "depth-one",
]
"""Logical-gate family selector for `autkit.find_code_gates`."""

ExportFormat: TypeAlias = Literal["json", "txt", "qasm", "stim", "pkl"]
"""Gate export file format written by `autkit.find_code_gates`."""

LogicalGroupName: TypeAlias = Literal["automorphism", "transversal", "clifford"]
"""Named generator set for logical-group compilation and membership."""

IsomorphismKind: TypeAlias = Literal["classical", "css", "qpcm", "dem"]
"""Code model for `autkit.find_code_isomorphism` and `autkit.validate_code_isomorphism`."""

IsomorphismAction: TypeAlias = Literal["qubit-permutation", "local-clifford"]
"""Allowed physical equivalence map for quantum code isomorphism."""

DemPreservation: TypeAlias = Literal["prepared-rowspace", "detector-and-observable-rowspaces"]
"""Rowspaces preserved by a detector-error-model isomorphism."""


__all__ = [
    "BinaryCodeInput",
    "CircuitOp",
    "CircuitPair",
    "CliffordGate",
    "CodeInput",
    "CodeKind",
    "CompletionMode",
    "CssCode",
    "DemPreservation",
    "Diagnostics",
    "ExactBackend",
    "ExportFormat",
    "GateFamily",
    "IsomorphismAction",
    "IsomorphismKind",
    "LoadedCode",
    "LogicalGroupName",
    "LowWeightMethod",
    "LowWeightRepresentation",
    "MatrixInput",
    "Permutation",
    "SearchEncoding",
    "SearchMethod",
    "SparseMatrix",
    "StabilizerCode",
    "StoreStorage",
    "Validation",
]
