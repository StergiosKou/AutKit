"""Compile logical Clifford actions and return orders and membership words.

Symplectic actions compare modulo Paulis; signed actions compare modulo
global phase. Resource limits leave compilation or queries undecided.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations, islice, permutations
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from .._validation import bounded_int as _index
from .._validation import positive_finite_float as _seconds
from ..automorphism.binary_code_helpers import exact_enumeration_memory_budget_bytes
from ..bindings._runtime import NATIVE_REBUILD_HINT, load_native
from ..runtime.deadline import remaining_sec, run_bounded
from ..quantum.pauli_tableau import (
    _is_symplectic_binary,
    as_binary_matrix,
    automorphism_generator_is_valid,
    omega_matrix,
    ops_to_symplectic,
)

if TYPE_CHECKING:
    from ..types import CircuitPair, CliffordGate

__all__ = [
    "Limits",
    "LogicalGroup",
    "Membership",
    "ResourceLimit",
    "StandardGateReport",
    "Word",
    "clifford_matrix",
    "full_clifford_order",
    "logical_actions_from_automorphisms",
    "standard_logical_gates",
    "symplectic_group_order",
]


class ResourceLimit(RuntimeError):
    """Compilation or query budget exhausted: no decision was certified.

    Attributes:
        statistics: For a stopped compilation, what the chain knew when it
            stopped (`orbit_lengths` so far, `probes`, `bound_levels`,
            `orbit_bound`, `exact` false and no `order_decimal`); otherwise
            `None`.
    """

    def __init__(self, *args: object, statistics: dict[str, Any] | None = None) -> None:
        super().__init__(*args)
        self.statistics = statistics


def _stopped(native: Any, exc: BaseException) -> ResourceLimit:
    """The `ResourceLimit` for a native stop, with the statistics the chain recorded."""
    stats = native.stopped_statistics()
    return ResourceLimit(str(exc), statistics=None if stats is None else dict(stats))


@dataclass(frozen=True)
class Limits:
    """Resource bounds for logical-group compilation and queries.

    `None` fields derive storage limits from `memory_budget_mb` and leave work
    bounded only by time.

    Attributes:
        max_orbit: Maximum labels in a single basic orbit.
        max_total_orbit: Total stored-orbit label allowance across levels.
        max_strong: Maximum strong generators in the stabilizer chain.
        max_slp: Maximum straight-line-program witness nodes.
        max_generators: Maximum input generators.
        max_work: Maximum group products and label actions per compilation or query.
        seconds: Time limit in seconds (`None` uses the enclosing call deadline).
        memory_budget_mb: Memory budget in MiB (`0` derives from available memory).
    """

    max_orbit: int | None = None
    max_total_orbit: int | None = None
    max_strong: int | None = None
    max_slp: int | None = None
    max_generators: int | None = None
    max_work: int | None = None
    seconds: float | None = None
    memory_budget_mb: int = 0

    def as_native(self, k: int, *, reserved_bytes: int = 0) -> dict[str, Any]:
        """Resolve concrete limits for a `k`-qubit native compilation.

        Args:
            k: Number of logical qubits.
            reserved_bytes: Bytes already held by dense generator and sign arrays.

        Returns:
            Dictionary of resolved integer and time limits for the native kernel.
        """
        derived = _memory_bounds(_index(k, "k", 0, MAX_LOGICAL_QUBITS), self.memory_budget_mb, reserved_bytes)
        out: dict[str, Any] = {}
        for name in ("max_orbit", "max_total_orbit", "max_strong", "max_slp", "max_generators", "max_work"):
            value = getattr(self, name)
            out[name] = derived[name] if value is None else _index(value, name, 1, 2**64 - 1)
        out["seconds"] = _time_limit(self.seconds)
        return out


# Model each orbit label as a tableau, its inverse, a label and an index entry.
# Witness accounting includes the node and its hash entry.
_TABLEAU_HEADER_BYTES = 64
_LABEL_OVERHEAD_BYTES = 80
_WITNESS_NODE_BYTES = 80
_NATIVE_ID_MAX = 2**32 - 1
_NO_TIME_LIMIT = float(2**40)


def _admit_owned_bytes(memory_budget_mb: int, owned_bytes: int) -> int:
    """The memory budget left after `owned_bytes` of wrapper-owned arrays; `ResourceLimit` when they exceed it."""
    budget = exact_enumeration_memory_budget_bytes(memory_budget_mb)
    if owned_bytes > budget:
        raise ResourceLimit(
            f"the dense generator arrays need {owned_bytes} bytes, more than the memory budget of {budget} bytes"
        )
    return budget - owned_bytes


def _memory_bounds(k: int, memory_budget_mb: int, reserved_bytes: int = 0) -> dict[str, int]:
    """Orbit, strong-generator, witness and generator bounds that fit the budget left after `reserved_bytes`."""
    budget = _admit_owned_bytes(memory_budget_mb, reserved_bytes)
    words = 1 << max(0, math.ceil(math.log2(max(1, math.ceil(k / 32)))))  # packed width of the native kernel
    tableau = _TABLEAU_HEADER_BYTES + 16 * k * words
    label = 2 * tableau + 8 * words + _LABEL_OVERHEAD_BYTES
    strong = max(1, budget // 8 // (2 * tableau))  # each strong generator is stored twice
    total_orbit = budget * 5 // 8 // label + 2 * k + 1  # each level's root label is the implicit identity
    return {
        "max_orbit": min(total_orbit, _NATIVE_ID_MAX),
        "max_total_orbit": total_orbit,
        "max_strong": strong,
        "max_slp": max(1, min(_NATIVE_ID_MAX, budget // 4 // _WITNESS_NODE_BYTES)),
        "max_generators": strong,
        "max_work": 2**64 - 1,
    }


def _time_limit(seconds: float | None) -> float:
    """`seconds` capped by the call deadline; `None` is the deadline alone (unbounded without one)."""
    own = None if seconds is None else _seconds(seconds)
    left = remaining_sec()
    bounds = [b for b in (own, left) if b is not None]
    return min(bounds) if bounds else _NO_TIME_LIMIT


def _native() -> Any:
    native = load_native("_logical_group_native")
    if native is None:  # pragma: no cover - build-dependent
        raise RuntimeError(f"autkit._logical_group_native is not built; {NATIVE_REBUILD_HINT}")
    return native


def _membership_batch_size(k: int) -> int:
    """Targets per membership batch: at most 8 MiB of dense matrices."""
    return max(1, min(1024, (8 * 1024 * 1024) // max(1, 4 * k * k)))


def _binary(value: object, name: str) -> np.ndarray:
    """Snapshot `value` as a strictly binary `uint8` array (no float truncation, no mod 2).

    The only copy is the `uint8` result: a wider integer input is checked in
    place by its minimum and maximum, a one-byte input after copying.
    """
    source = np.asarray(value)
    if source.dtype.kind not in "biu":
        raise TypeError(f"{name} must have integer or boolean entries")
    if source.dtype.itemsize == 1:
        arr = np.array(source, dtype=np.uint8, copy=True, order="C")  # int8 -1 becomes 255 and is refused
        if arr.size and int(arr.max()) > 1:
            raise ValueError(f"{name} must be strictly binary")
        return arr
    if source.size and (int(source.min()) < 0 or int(source.max()) > 1):
        raise ValueError(f"{name} must be strictly binary")
    return np.array(source, dtype=np.uint8, copy=True, order="C")


def _nested_shape(value: object) -> tuple[int, ...]:
    """The shape `np.asarray(value)` would have, read without materializing it (first items of nested sequences)."""
    if isinstance(value, np.ndarray):
        return tuple(int(d) for d in value.shape)
    shape: list[int] = []
    item = value
    while isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
        shape.append(len(item))
        if not item:
            return tuple(shape)
        item = item[0]
    if isinstance(item, np.ndarray):
        shape.extend(int(d) for d in item.shape)
    return tuple(shape)


def _sign_entries(signs: object, rows: int, width: int) -> int:
    """Entries of supplied `signs` (`0` for `None`), refusing a shape other than `[rows, width]` before reading it."""
    if signs is None:
        return 0
    shape = _nested_shape(signs)
    if shape != (rows, width):
        raise ValueError(f"signs must have shape {(rows, width)}")
    return rows * width


def _input_bytes(value: object, entries: int) -> int:
    """Bytes of reading `entries` input entries as the `uint8` copy, plus an int64 array for a sequence input."""
    return entries * (1 if isinstance(value, np.ndarray) else 9)


MAX_LOGICAL_QUBITS = 1024
"""Widest logical group the native kernel compiles (`k` logical qubits)."""

MAX_FLAT_WORD_LEAVES = 100_000
"""Generator leaves a compressed word may expand to when it is flattened into runs."""


@dataclass(frozen=True)
class Word:
    """A straight-line program over the original generators.

    `nodes` are `(op, a, b)` triples in topological order: `op` 0 is the
    identity, 1 the original generator `a`, 2 the product `a` then `b`,
    3 the inverse of `a`. `root` names the node that equals the target.
    """

    nodes: tuple[tuple[int, int, int], ...]
    root: int
    generator_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        # Imported certificates are public data: reject cycles before walking.
        nodes = tuple(tuple(node) for node in self.nodes)
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "generator_ids", tuple(self.generator_ids))
        _index(self.root, "word root", 0, len(nodes) - 1)
        for i, node in enumerate(nodes):
            if len(node) != 3 or any(type(v) is not int or v < 0 for v in node):
                raise ValueError("word nodes must be nonnegative integer (op, a, b) triples")
            op, a, b = node
            if op > 3 or (op == 0 and (a or b)) or (op in (1, 3) and b):
                raise ValueError("invalid word operation")
            if (op in (2, 3) and a >= i) or (op == 2 and b >= i):
                raise ValueError("word must be a topologically ordered DAG")
            if op == 1 and a >= len(self.generator_ids):
                raise ValueError("word refers to an unknown original generator")

    @classmethod
    def _from_native(
        cls,
        nodes: tuple[tuple[int, int, int], ...],
        root: int,
        generator_ids: tuple[str, ...],
    ) -> Word:
        """Construct a Word from a trusted native chain witness without re-validating the DAG."""
        word = object.__new__(cls)
        object.__setattr__(word, "nodes", nodes)
        object.__setattr__(word, "root", root)
        object.__setattr__(word, "generator_ids", generator_ids)
        return word

    def tokens(self, max_leaves: int = MAX_FLAT_WORD_LEAVES) -> list[int]:
        """Chronological tokens `+/-(position + 1)`; negative means the inverse.

        A compressed program can expand to a word that is exponentially long,
        so the expansion stops with `ResourceLimit` after `max_leaves`
        terminal visits, including identity leaves in imported programs.
        """
        out: list[int] = []
        for position, power in self._position_runs(max_leaves):
            token = (position + 1) if power > 0 else -(position + 1)
            out.extend([token] * abs(power))
        return out

    def _position_runs(self, max_leaves: int) -> list[tuple[int, int]]:
        max_leaves = _index(max_leaves, "max_leaves", 0, 2**63 - 1)
        nodes = self.nodes
        root = self.root
        n = root + 1
        reachable = [False] * n
        reachable[root] = True
        for i in range(root, -1, -1):
            if not reachable[i]:
                continue
            op, a, b = nodes[i]
            if op == 3:
                reachable[a] = True
            elif op == 2:
                reachable[a] = True
                reachable[b] = True
        leaves = [0] * n
        for i in range(n):
            if not reachable[i]:
                continue
            op, a, b = nodes[i]
            if op in (0, 1):
                leaves[i] = 1
            elif op == 3:
                leaves[i] = leaves[a]
            else:
                leaves[i] = leaves[a] + leaves[b]
            if leaves[i] > max_leaves:
                raise ResourceLimit("flat word too long; keep the compressed program")
        # Collapse unary inverse chains once in topological order so the stack walk is O(n + leaves[root]).
        resolved_idx = list(range(n))
        resolved_inv = [False] * n
        for i in range(n):
            if reachable[i] and nodes[i][0] == 3:
                a = nodes[i][1]
                resolved_idx[i] = resolved_idx[a]
                resolved_inv[i] = not resolved_inv[a]
        runs: list[tuple[int, int]] = []
        stack: list[tuple[int, bool]] = [(root, False)]
        while stack:
            idx, inv = stack.pop()
            if resolved_inv[idx]:
                inv = not inv
            idx = resolved_idx[idx]
            op, a, b = nodes[idx]
            if op == 0:
                continue
            if op == 1:
                power = -1 if inv else 1
                if runs and runs[-1][0] == a:
                    merged = runs[-1][1] + power
                    if merged == 0:
                        runs.pop()
                    else:
                        runs[-1] = (a, merged)
                else:
                    runs.append((a, power))
            else:
                if inv:
                    stack.append((a, True))
                    stack.append((b, True))
                else:
                    stack.append((b, False))
                    stack.append((a, False))
        return runs

    def runs(self, max_leaves: int = MAX_FLAT_WORD_LEAVES) -> list[tuple[str, int]]:
        """Chronological `(generator_id, power)` runs; a negative power is the inverse."""
        return [(self.generator_ids[position], power) for position, power in self._position_runs(max_leaves)]

    def text(self, max_leaves: int = MAX_FLAT_WORD_LEAVES) -> str:
        """Render the word as `a1 * a3^-1 * a2^2` (1-based generator positions)."""
        parts = [
            f"a{position + 1}" if power == 1 else f"a{position + 1}^{power}"
            for position, power in self._position_runs(max_leaves)
        ]
        return " * ".join(parts) if parts else "1"


@dataclass(frozen=True)
class Membership:
    """One membership answer; `word` is set for members when a word was requested.

    `failure_level` is the chain level, in the chain's base order, where a
    non-member's sift stopped.
    """

    member: bool
    word: Word | None
    word_verified: bool
    failure_level: int | None

    @property
    def status(self) -> str:
        """`"member"` or `"not_member"`."""
        return "member" if self.member else "not_member"


@dataclass(frozen=True)
class StandardGateReport:
    """Which standard logical gates a group contains and how to build them."""

    k: int
    order: int
    full_clifford_group: bool
    gates: dict[str, list[tuple[str, int]] | None] = field(default_factory=dict)
    unexpanded: tuple[str, ...] = ()
    """Members whose word is too long to flatten; their `gates` entry is `None`."""

    @property
    def found(self) -> list[str]:
        """Names of the standard gates the group contains."""
        return [name for name, word in self.gates.items() if word is not None or name in self.unexpanded]

    @property
    def missing(self) -> list[str]:
        """Names of the standard gates the group does not contain."""
        return [name for name, word in self.gates.items() if word is None and name not in self.unexpanded]


def full_clifford_order(k: int) -> int:
    """Order of `Sp(2k, 2)`, the logical Clifford group of `k` qubits modulo Paulis."""
    k = _index(k, "k", 0, MAX_LOGICAL_QUBITS)
    out = 2 ** (k * k)
    for i in range(1, k + 1):
        out *= 4**i - 1
    return int(out)


def _standard_gate_names(k: int) -> Iterable[str]:
    for i in range(k):
        for kind in ("H", "S", "XYZ", "XZY"):
            yield f"{kind}_{i}"
    for kind, pairs in (
        ("SWAP", combinations(range(k), 2)),
        ("CNOT", permutations(range(k), 2)),
        ("CZ", combinations(range(k), 2)),
    ):
        for i, j in pairs:
            yield f"{kind}_({i},{j})"


_NAMED_GATE_OPS = {
    "H": ("h",),
    "S": ("s",),
    "XYZ": ("s", "h"),  # S then H
    "XZY": ("h", "s"),  # H then S
    "SWAP": ("swap",),
    "CNOT": ("cx",),
    "CZ": ("cz",),
}
_ONE_QUBIT_OPS = frozenset({"h", "s", "sdg", "x", "y", "z"})
_TWO_QUBIT_OPS = frozenset({"cx", "cz", "swap"})
_ALL_GATE_OPS = _ONE_QUBIT_OPS | _TWO_QUBIT_OPS
_SINGLE_GATE_RE = re.compile(r"(H|S|XYZ|XZY)_(0|[1-9][0-9]*)")
_PAIR_GATE_RE = re.compile(r"(SWAP|CNOT|CZ)_\((0|[1-9][0-9]*),(0|[1-9][0-9]*)\)")


def _named_gate_ops(k: int, name: str) -> list[tuple[object, ...]]:
    """Circuit of a standard gate name (`H_i`, `S_i`, `XYZ_i`, `XZY_i`, `SWAP/CNOT/CZ_(i,j)`)."""
    single = _SINGLE_GATE_RE.fullmatch(name)
    if single:
        q = int(single.group(2))
        if q < k:
            return [(op, q) for op in _NAMED_GATE_OPS[single.group(1)]]
    else:
        pair = _PAIR_GATE_RE.fullmatch(name)
        if pair:
            kind, i, j = pair.group(1), int(pair.group(2)), int(pair.group(3))
            if max(i, j) < k and i != j and (kind == "CNOT" or i < j):
                return [(_NAMED_GATE_OPS[kind][0], i, j)]
    raise ValueError(f"unknown standard gate: {name}")


def _circuit_matrix(ops: Sequence[tuple[object, ...]], k: int) -> np.ndarray:
    # Packed columns amortize unpacking on long circuits. For a few
    # gates on a wide register it is cheaper to touch only their columns.
    if len(ops) > max(2, k // 4):
        return ops_to_symplectic(ops, n_qubits=k).view(np.uint8)
    d = 2 * k
    mat = np.zeros((d, d), dtype=np.uint8)
    if d:
        mat.flat[:: d + 1] = 1
    for op in ops:
        gate = op[0]
        if gate == "h":
            q = int(cast(int, op[1]))
            tmp = mat[:, q].copy()
            mat[:, q] = mat[:, k + q]
            mat[:, k + q] = tmp
        elif gate == "s" or gate == "sdg":
            q = int(cast(int, op[1]))
            mat[:, k + q] ^= mat[:, q]
        elif gate == "cx":
            a, b = int(cast(int, op[1])), int(cast(int, op[2]))
            mat[:, b] ^= mat[:, a]
            mat[:, k + a] ^= mat[:, k + b]
        elif gate == "cz":
            a, b = int(cast(int, op[1])), int(cast(int, op[2]))
            mat[:, k + a] ^= mat[:, b]
            mat[:, k + b] ^= mat[:, a]
        elif gate == "swap":
            a, b = int(cast(int, op[1])), int(cast(int, op[2]))
            tmp = mat[:, a].copy()
            mat[:, a] = mat[:, b]
            mat[:, b] = tmp
            tmp = mat[:, k + a].copy()
            mat[:, k + a] = mat[:, k + b]
            mat[:, k + b] = tmp
    return mat


def _standard_gate(k: int, name: str) -> np.ndarray:
    return _circuit_matrix(_named_gate_ops(k, name), k)


def _is_operation(value: object) -> bool:
    """Whether `value` is one circuit operation: a non-string sequence that starts with a gate name."""
    return isinstance(value, Sequence) and not isinstance(value, str) and len(value) > 0 and isinstance(value[0], str)


def _is_matrix_form(gate: object) -> bool:
    """Whether a gate is given as a matrix: an array, or a non-empty sequence that holds no operation."""
    if isinstance(gate, np.ndarray):
        return True
    if isinstance(gate, str) or not isinstance(gate, Sequence) or _is_operation(gate):
        return False
    return bool(gate) and not any(_is_operation(op) for op in gate)


def _gate_ops(gate: object, k: int) -> list[tuple[object, ...]] | None:
    """Validated, normalized circuit of a gate name or circuit; `None` for a matrix.

    The form is read from the structure: a string is a name, an array is a
    matrix, a sequence that starts with a name is one operation, a sequence
    holding an operation (or nothing) is a circuit and any other sequence is
    a matrix; other iterables are circuits.
    """
    if isinstance(gate, str):
        return _named_gate_ops(k, gate.strip())
    if _is_matrix_form(gate):
        return None
    ops = [gate] if _is_operation(gate) else cast(Iterable[object], gate)
    circuit: list[tuple[object, ...]] = []
    for i, op in enumerate(ops):
        if i and i % 1024 == 0:
            remaining_sec()
        if not isinstance(op, Sequence) or isinstance(op, str) or not op:
            raise ValueError(f"malformed gate operation {op!r}")
        name = str(op[0])
        arity = 2 if name in _TWO_QUBIT_OPS else 1
        if name not in _ALL_GATE_OPS or len(op) != arity + 1:
            raise ValueError(f"unsupported gate operation {op!r}")
        a = _index(op[1], "qubit index", 0, k - 1)
        if arity == 1:
            circuit.append((name, a))
            continue
        b = _index(op[2], "qubit index", 0, k - 1)
        if a == b:
            raise ValueError(f"gate operation {op!r} repeats a qubit")
        circuit.append((name, a, b))
    return circuit


def standard_logical_gates(k: int, names: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """Symplectic matrices for the selected standard logical gates on `k` qubits.

    Names are `H_i`, `S_i`, `XYZ_i`, `XZY_i`, `SWAP_(i,j)`,
    `CNOT_(i,j)` and `CZ_(i,j)` with zero-based indices. SWAP and CZ
    require i < j; CNOT is directed. In the row-action convention,
    `XZY_i = H_i @ S_i` (H then S) and `XYZ_i = S_i @ H_i` (S then H),
    modulo Paulis. With `names=None` return the full listed target set;
    pass explicit names for large k to avoid O(k**4) dense output storage.
    """
    k = _index(k, "k", 0, MAX_LOGICAL_QUBITS)
    selected = _standard_gate_names(k) if names is None else names
    return {name: _standard_gate(k, name) for name in selected}


def clifford_matrix(gate: CliffordGate, k: int) -> npt.NDArray[np.uint8]:
    """Return a logical Clifford's binary symplectic matrix modulo Paulis.

    Row `i` is the image of `X_i` and row `k + i` is the image of `Z_i`; circuit
    operations compose left to right (`A` then `B` has matrix `A @ B`).

    Args:
        gate: Standard gate name (`"H_i"`, `"S_i"`, `"XYZ_i"`, `"XZY_i"`,
            `"SWAP_(i,j)"`, `"CNOT_(i,j)"`, `"CZ_(i,j)"`), operation, circuit or
            `2k x 2k` binary symplectic matrix.
        k: Number of logical qubits.

    Returns:
        Validated `(2k, 2k)` `uint8` symplectic matrix.

    Raises:
        ValueError: The gate name, operation or matrix is invalid.

    Example:
        >>> from autkit import clifford_matrix
        >>> clifford_matrix("H_0", 1).tolist()
        [[0, 1], [1, 0]]
    """
    k = _index(k, "k", 0, MAX_LOGICAL_QUBITS)
    ops = _gate_ops(gate, k)
    if ops is not None:
        return _circuit_matrix(ops, k)
    out = _binary(gate, "gate")
    if out.shape != (2 * k, 2 * k) or (k and not _is_symplectic_binary(out)):
        raise ValueError(f"gate matrix must be a symplectic [{2 * k}, {2 * k}] matrix")
    return out


_SELF_INVERSE_OPS = {"h", "x", "y", "z", "cx", "cz", "swap", "xcx", "ycy"}
_INVERSE_OP_NAMES = {"s": "sdg", "t": "tdg", "sqrt_x": "sqrt_x_dag", "sqrt_y": "sqrt_y_dag"}
_INVERSE_OP_NAMES.update({value: key for key, value in _INVERSE_OP_NAMES.items()})


def _inverse_ops(ops: Sequence[Sequence[object]]) -> list[tuple[object, ...]]:
    """Inverse of a circuit: reversed, each gate replaced by its inverse (`s`/`sdg` etc.)."""
    out: list[tuple[object, ...]] = []
    for op in reversed(list(ops)):
        name = str(op[0])
        if name in _INVERSE_OP_NAMES:
            out.append((_INVERSE_OP_NAMES[name], *op[1:]))
        elif name in _SELF_INVERSE_OPS:
            out.append((name, *op[1:]))
        else:
            raise ValueError(f"no inverse rule for operation {op!r}")
    return out


def _pauli_frame(circuit: Sequence[Sequence[object]], target: CliffordGate, k: int) -> list[tuple[object, ...]]:
    """Logical Pauli ops `P` with `circuit == target` followed by `P` (empty when none).

    `target` signs come from its circuit (named gates use their standard
    circuit); a matrix target means the canonical-positive images.
    """
    from ..quantum.pauli_tableau import _clifford_circuit_signs

    return _pauli_frame_from_signs(_clifford_circuit_signs([tuple(op) for op in circuit], k), target, k)


def _pauli_frame_from_signs(have: np.ndarray, target: CliffordGate, k: int) -> list[tuple[object, ...]]:
    """`_pauli_frame` of a Clifford given by the signs (`0`/`2` per basis image) of its images.

    The Pauli `P` anticommutes with exactly the flipped images `R_i`:
    `P Omega R^T = flips`. A symplectic `R` has `(Omega R^T)^-1 = Omega R`,
    so `P = (flips Omega) R`, the XOR of the rows of `R` picked by `flips`
    with its X and Z halves swapped.
    """
    from ..quantum.pauli_tableau import _clifford_circuit_signs

    target_ops = _gate_ops(target, k)
    want = np.zeros(2 * k, dtype=np.int64) if target_ops is None else _clifford_circuit_signs(target_ops, k)
    flips = ((np.asarray(have, dtype=np.int64) - want) % 4) // 2 != 0
    if not flips.any():
        return []
    images = clifford_matrix(target, k) if target_ops is None else _circuit_matrix(target_ops, k)
    picked = np.concatenate((flips[k:], flips[:k]))
    pauli = np.bitwise_xor.reduce(images[picked], axis=0)
    return [
        ("y" if pauli[q] and pauli[k + q] else "x" if pauli[q] else "z", q)
        for q in range(k)
        if pauli[q] or pauli[k + q]
    ]


# Physical gates a generator circuit may use: the Clifford gates of
# `circuits.circuit_from_ops`, each with its inverse in `_inverse_ops`.
_CLIFFORD_CIRCUIT_OPS = _SELF_INVERSE_OPS | {"s", "sdg", "sqrt_x", "sqrt_x_dag", "sqrt_y", "sqrt_y_dag"}
_CIRCUIT_ROW_KEYS = {"id", "physical_ops", "logical_ops", "family", "fold_plane"}


@dataclass(frozen=True)
class _CircuitGenerator:
    """One generator given by its circuits; `logical` is `None` when it is to be derived."""

    id: str
    physical_ops: list[tuple[object, ...]]
    logical: Any


def _is_circuit(value: object) -> bool:
    """True for a list or tuple of operations (each a non-text sequence), including an empty one."""
    return isinstance(value, (list, tuple)) and all(
        isinstance(op, (list, tuple)) and op and isinstance(op[0], str) for op in value
    )


def _is_circuit_generator(item: object) -> bool:
    if isinstance(item, Mapping):
        return "physical_ops" in item
    # A (physical_ops, logical) pair has a circuit as its first element.
    return isinstance(item, (list, tuple)) and len(item) == 2 and _is_circuit(item[0])


def _circuit_generators(generators: object, *, n_qubits: int | None = None) -> list[_CircuitGenerator] | None:
    """Parse generators given as `(physical_ops, logical)` pairs or `{"physical_ops", "logical_ops"}` rows.

    Returns `None` when the generators are plain logical gates. Physical
    operations are normalized (`cnot` -> `cx`, ...) and must be Clifford
    gates on qubits below `n_qubits` (when given). A row's optional `"id"`
    names it; other generators are named by their positions.
    """
    if isinstance(generators, (str, np.ndarray)):
        return None
    items = generators if isinstance(generators, list) else list(cast(Iterable[object], generators))
    kinds = [_is_circuit_generator(item) for item in items]
    if not any(kinds):
        return None
    if not all(kinds):
        raise ValueError("give every generator as a (physical_ops, logical) pair or row, or none of them")
    from ..quantum.circuits import _normalize_operations

    out: list[_CircuitGenerator] = []
    for position, item in enumerate(items):
        if isinstance(item, Mapping):
            unknown = set(item) - _CIRCUIT_ROW_KEYS
            if unknown:
                raise ValueError(f"generator {position}: unknown keys {sorted(unknown)}")
            gid, physical, logical = str(item.get("id", position)), item["physical_ops"], item.get("logical_ops")
        else:
            gid, (physical, logical) = str(position), cast(Sequence[Any], item)
        try:
            ops = _normalize_operations(physical, n_qubits=n_qubits)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"generator {gid!r}: {exc}") from None
        for op in ops:
            if op[0] not in _CLIFFORD_CIRCUIT_OPS:
                raise ValueError(f"generator {gid!r}: physical operation {op!r} is not a Clifford gate")
        out.append(_CircuitGenerator(gid, ops, logical))
    return out


def _word_ops(
    runs: Iterable[tuple[Any, int]], circuits: Mapping[Any, Sequence[Sequence[object]]]
) -> list[tuple[object, ...]]:
    """The circuit of a word: its generators' circuits in word order, the inverse for a negative power."""
    out: list[tuple[object, ...]] = []
    for key, power in runs:
        ops = [tuple(op) for op in circuits[key]]
        if power < 0:
            ops = _inverse_ops(ops)
        out.extend(ops * abs(power))
        remaining_sec()
    return out


def _checked_generator_rows(
    generators: Sequence[_CircuitGenerator], context: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Gate rows (`id`, `family`, `uact`, `physical_ops`, `logical_ops`) of circuit generators checked on a code.

    `context` is the code's exact tableau context. Each physical circuit must
    map every stabilizer to a stabilizer with its sign; its logical action is
    computed exactly in the context's logical basis and must equal the stated
    logical gate modulo logical Paulis. The row's `logical_ops` is the stated
    circuit followed by the logical Pauli that makes it the exact action of
    `physical_ops` (derived from the physical circuit when no logical gate is
    stated). A failed check raises `ValueError` naming the generator.
    """
    from ..quantum.pauli_tableau import circuit_logical_action, symplectic_to_clifford_ops

    k = int(context["k"])
    rows: list[dict[str, Any]] = []
    for generator in generators:
        action = circuit_logical_action(dict(context), generator.physical_ops)
        if action is None:
            raise ValueError(f"generator {generator.id!r}: the physical circuit does not preserve the stabilizer group")
        uact, signs = action
        if generator.logical is None:
            logical = symplectic_to_clifford_ops(uact, signs=signs // 2)[1] if k else []
        else:
            try:
                ops = _gate_ops(generator.logical, k)
                stated = clifford_matrix(generator.logical, k) if ops is None else _circuit_matrix(ops, k)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"generator {generator.id!r}: {exc}") from None
            if not np.array_equal(stated, uact):
                raise ValueError(
                    f"generator {generator.id!r}: the physical circuit acts as a different logical gate "
                    "than its logical_ops, modulo logical Paulis"
                )
            if ops is None:
                ops = symplectic_to_clifford_ops(stated)[1] if k else []
            logical = ops + _pauli_frame_from_signs(signs, cast("CliffordGate", ops), k)
        rows.append(
            {
                "id": generator.id,
                "family": "supplied",
                "uact": uact,
                "physical_ops": generator.physical_ops,
                "logical_ops": logical,
            }
        )
    return rows


def _matrix_stack(gates: Sequence[Any] | np.ndarray, k: int) -> np.ndarray:
    """Prepare gates for LogicalGroup, which validates dense arrays on entry."""
    if isinstance(gates, np.ndarray):
        return gates
    stack = np.empty((len(gates), 2 * k, 2 * k), dtype=np.uint8)
    for i, gate in enumerate(gates):
        if i % 256 == 0:
            remaining_sec()
        stack[i] = clifford_matrix(gate, k)
    return stack


def _generated_group_contains(
    generators: Sequence[CliffordGate] | Sequence[CircuitPair] | npt.ArrayLike,
    element: CliffordGate | None = None,
    *,
    elements: Sequence[CliffordGate] | np.ndarray | None = None,
    k: int | None = None,
    limits: Limits | None = None,
    threads: int = 0,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Decide `element` (or each of `elements`) in the group the logical `generators` generate.

    The body of `logical_gate_membership(None, ...)`: generators and targets
    are logical Cliffords modulo Paulis, compiled once into one chain. Circuit
    generators (all of them or none) also give each member's physical
    circuit, taken as stated. The result has `status` (`"ok"`, `"undecided"`
    for a resource limit, `"timeout"` for the deadline), `group_order`, `k`
    and the verdicts (`member`, `word` of `(generator position, power)` runs,
    `word_verified`, `physical_ops` for circuit generators).
    """
    batch = elements is not None
    if batch == (element is not None):
        raise ValueError("pass exactly one of element and elements")
    targets: Sequence[Any] | np.ndarray = [element]
    if elements is not None:
        targets = elements if isinstance(elements, np.ndarray) else list(elements)
    elif isinstance(element, np.ndarray) and element.ndim == 2:
        targets = element[None, :, :]
    limits = _DEFAULT_LIMITS if limits is None else limits
    known: dict[str, Any] = {"k": None, "circuits": False}

    def verdict() -> dict[str, Any]:
        out: dict[str, Any] = {"member": None, "word": None, "word_verified": False}
        if known["circuits"]:
            out["physical_ops"] = None
        return out

    def decide() -> dict[str, Any]:
        from .membership import _membership_batches, _query_threads, _verified_runs

        # Snapshot one-shot iterables before inspecting them for circuit pairs.
        items: Any = generators if isinstance(generators, np.ndarray) else list(cast(Iterable[Any], generators))
        if isinstance(items, np.ndarray) and items.ndim == 2:
            items = items[None, :, :]
        circuits = _circuit_generators(items)
        if circuits is not None:
            missing = [g.id for g in circuits if g.logical is None]
            if missing:
                raise ValueError(f"generators {missing} need logical_ops: without a code nothing derives them")
            items = [g.logical for g in circuits]
        width = k
        if width is None:
            for inputs in (items, targets):
                if isinstance(inputs, np.ndarray) and inputs.ndim == 3:
                    width = inputs.shape[1] // 2
                    break
                matrix = next((g for g in inputs if _is_matrix_form(g) and np.ndim(g) == 2), None)
                if matrix is not None:
                    width = int(np.shape(matrix)[0]) // 2
                    break
            if width is None:
                raise ValueError("k is required when no generator or element is given as a matrix")
        width = _index(width, "k", 0, MAX_LOGICAL_QUBITS)
        known.update(k=width, circuits=circuits is not None)
        results = [verdict() for _ in range(len(targets))]
        out: dict[str, Any] = {"status": "ok", "group_order": None, "k": width}
        remaining_sec()
        stack = _matrix_stack(items, width)
        try:
            group = LogicalGroup(stack, k=width, limits=limits)
            answers = _membership_batches(
                group, targets, threads=_query_threads(threads, width), seconds=limits.seconds
            )
        except ResourceLimit as exc:
            # Propagate DeadlineExceeded if the call deadline expired.
            remaining_sec()
            out.update(status="undecided", error=str(exc))
            return _batch_or_single(out, results, batch)
        out["group_order"] = group.order
        physical = {i: g.physical_ops for i, g in enumerate(circuits)} if circuits is not None else None
        for position, (result, answer) in enumerate(zip(results, answers, strict=True)):
            if position % 256 == 0:
                remaining_sec()
            result.update(member=answer.member, word_verified=answer.word_verified)
            runs, error = _verified_runs(answer)
            if error is not None:
                result["word_error"] = error
            if runs is not None:
                result["word"] = [(int(index), power) for index, power in runs]
                if physical is not None:
                    result["physical_ops"] = _word_ops(result["word"], physical)
        remaining_sec()
        return _batch_or_single(out, results, batch)

    def expired(message: str) -> dict[str, Any]:
        out: dict[str, Any] = {"status": "timeout", "group_order": None, "k": known["k"], "error": message}
        results = [verdict() for _ in range(len(targets))]
        return _batch_or_single(out, results, batch)

    return run_bounded(timeout_sec, decide, expired)


def _batch_or_single(out: dict[str, Any], results: list[dict[str, Any]], batch: bool) -> dict[str, Any]:
    """`out` with `results` for a batch of targets, or with the one target's fields merged in."""
    if batch:
        return {**out, "results": results}
    return {**results[0], **out}


def logical_actions_from_automorphisms(
    stabilizers: object,
    permutations: object,
    *,
    logicals: object | None = None,
    threads: int = 0,
) -> dict[str, Any]:
    """Convert automorphism permutations to logical actions (`uact`) and record the basis.

    `stabilizers` are symplectic `[X|Z]` rows, `permutations` the tripled
    QPCM permutation generators (degree `3n`) returned by the automorphism
    search, `logicals` an optional `[2k, 2n]` basis `[LX; LZ]` (the
    canonical basis of the stabilizers is used when omitted). The payload's
    `logical_basis` is the basis every `uact` refers to: the supplied one
    when its pairing is already canonical, otherwise its aligned tableau form.
    """
    from ..quantum.pauli_tableau import run_automorphism_actions_native

    s_rows = as_binary_matrix(stabilizers)
    l_rows = np.zeros((0, s_rows.shape[1]), np.uint8) if logicals is None else as_binary_matrix(logicals)
    return dict(
        run_automorphism_actions_native(
            s_rows, l_rows, permutations, include_physical_symplectic=False, threads=threads
        )
    )


_DEFAULT_LIMITS = Limits()


def symplectic_group_order(matrices: object, *, seconds: float | None = None) -> int | None:
    """Exact order of the group generated by `[2m, 2m]` symplectic matrices.

    Returns `None` (undecided) when a resource limit stops the compilation
    or the matrices act on more than 1024 qubits.
    """
    stack = [_binary(m, "matrix") for m in matrices]  # type: ignore[attr-defined]
    if not stack:
        return 1
    dim = int(stack[0].shape[0]) if stack[0].ndim == 2 else -1
    if dim < 0 or dim % 2 != 0 or any(mat.ndim != 2 or mat.shape != (dim, dim) for mat in stack):
        raise ValueError("matrices must have uniform [2m, 2m] shape")
    if dim > 2 * MAX_LOGICAL_QUBITS:
        for mat in stack:
            if not _is_symplectic_binary(mat):
                raise ValueError("matrix is not symplectic in row [X|Z] convention")
        return None  # beyond the kernel's width: undecided
    try:
        return LogicalGroup(np.array(stack, dtype=np.uint8), limits=Limits(seconds=seconds)).order
    except ResourceLimit:
        return None


class LogicalGroup:
    """The group generated by logical Clifford actions, compiled for exact queries.

    `generators` is a `[r, 2k, 2k]` stack (or list) of symplectic matrices
    in the row-vector `[X|Z]` convention. In `phase="signed"` mode every
    generator also needs `signs` (`[r, 2k]` bits, one per basis-Pauli
    image). `generator_ids` name the generators in returned words; they
    default to their positions. Supports 0 <= k <= 1024.

    Compilation is deterministic. The base starts at the smallest capped
    unit-label orbit, counting with a fourfold-growing cap; other qubits follow
    by capped orbit size. In unsigned mode a smallest Z orbit can exchange all
    X/Z labels first. This frame change leaves answers and words unchanged.
    Orbits through 4096 labels store representatives and inverses; larger ones
    use Schreier trees, adding representatives after a full orbit's worth of
    sifts when storage fits. Products of residual factors are delayed until a
    strong generator is kept. Known-bound orbits grow breadth-first to half
    their bound, then try missing labels through up to 16 generators, latest
    first; yield below 1/16 returns to breadth-first batches. Labels fitting 27
    bits, including signs, can use a budgeted presence bitset.
    Invariant-subspace bounds activate beyond 4096 labels at a later level or
    65536 Schreier pairs. Before scanning a later level above 16384 pairs,
    shallow deterministic probes use at most 1/64 of its pair count. Probes only
    add group elements; orbit bounds and Schreier completion prove completeness.
    """

    def __init__(
        self,
        generators: object,
        *,
        k: int | None = None,
        phase: str = "symplectic",
        signs: object | None = None,
        generator_ids: Sequence[str] | None = None,
        limits: Limits = _DEFAULT_LIMITS,
        discovery_complete: bool = False,
    ) -> None:
        if phase not in ("symplectic", "signed"):
            raise ValueError("phase must be 'symplectic' or 'signed'")
        if not isinstance(limits, Limits):
            raise TypeError("limits must be a Limits instance")
        if type(discovery_complete) is not bool:
            raise TypeError("discovery_complete must be a boolean")
        self._discovery_complete = discovery_complete
        # `extend` runs one extension at a time, from naming the new generators
        # to publishing them; `_published` signals each publication to the
        # queries whose words already name the new generators.
        self._extend_lock = threading.Lock()
        self._published = threading.Condition()
        self._logical_basis: np.ndarray | None = None
        self._logical_basis_signs: np.ndarray | None = None
        self.basis_fingerprint: str | None = None
        # The wrapper keeps a byte per generator and sign entry: admit them
        # before anything is materialized or copied.
        # The native chain copies both again while it compiles.
        shape = _nested_shape(generators)
        entries = math.prod(shape)
        if len(shape) == 3:
            rows, width = shape[0], shape[1]
        else:  # an empty generator set takes its width from k
            rows, width = 0, 2 * _index(k, "k", 0, MAX_LOGICAL_QUBITS) if k is not None else 0
        sign_entries = _sign_entries(signs, rows, width) if signs is not None else 0
        reading = _input_bytes(generators, entries) + _input_bytes(signs, sign_entries)
        _admit_owned_bytes(limits.memory_budget_mb, reading + entries + sign_entries)
        arr = np.asarray(generators)
        if arr.ndim == 1 and arr.size == 0:
            if k is None:
                raise ValueError("k is required for an empty generator set")
            arr = np.zeros(
                (0, 2 * _index(k, "k", 0, MAX_LOGICAL_QUBITS), 2 * _index(k, "k", 0, MAX_LOGICAL_QUBITS)),
                dtype=np.uint8,
            )
        arr = _binary(arr, "generators")
        if arr.ndim != 3 or arr.shape[1] != arr.shape[2] or arr.shape[1] % 2:
            raise ValueError("generators must have shape [r, 2k, 2k]")
        width = int(arr.shape[1] // 2)
        if k is not None and _index(k, "k", 0, MAX_LOGICAL_QUBITS) != width:
            raise ValueError("k disagrees with the generator dimensions")
        self._k = _index(width, "k", 0, 1024)
        self._phase = phase
        self._limits = limits
        self._generators = arr
        self._signs = self._coerce_signs(signs, (arr.shape[0], 2 * self._k))
        ids = tuple(str(i) for i in range(arr.shape[0])) if generator_ids is None else tuple(generator_ids)
        if len(ids) != arr.shape[0] or len(set(ids)) != len(ids) or any(not isinstance(x, str) or not x for x in ids):
            raise ValueError("generator_ids must be distinct non-empty strings, one per generator")
        self.generator_ids = ids
        native = _native()
        # The wrapper's arrays and the native input copy of them.
        bounds = limits.as_native(self._k, reserved_bytes=2 * self._owned_bytes())
        if arr.shape[0] > bounds["max_generators"]:
            raise ResourceLimit("input generator limit")
        try:
            self._group = native.compile_group(arr, self._signs, self._k, phase == "signed", bounds)
        except native.ResourceLimit as exc:
            raise _stopped(native, exc) from None
        self._usable = True
        self._statistics = dict(self._group.statistics())

    def _require_usable(self) -> None:
        if not self._usable:
            raise RuntimeError("LogicalGroup is unusable after a stopped extend")

    def extend(
        self,
        generators: object,
        *,
        signs: object | None = None,
        limits: Limits | None = None,
        generator_ids: Sequence[str] | None = None,
    ) -> None:
        """Add symplectic generators (`[r, 2k, 2k]`) to the compiled group, in place.

        The chain is extended in place: orbit points and checked
        Schreier pairs are kept. `limits` bounds this extension (default: the
        group's limits). Concurrent extensions run one at a time, and the
        wait for another one counts against this extension's time limit. A
        `ResourceLimit` from the native extension leaves the group unusable;
        one raised before it (the memory admission of the generator arrays, or
        the time limit passing while waiting) changes nothing.

        Args:
            generators: Symplectic matrices of shape `[r, 2k, 2k]`.
            signs: Image signs of the new generators, required by a signed group.
            limits: Bounds of this extension; default the group's limits.
            generator_ids: Distinct non-empty names of the new generators, none
                already in `generator_ids`. Default: each new generator takes
                its position, or the smallest larger unused integer string when
                a supplied name already holds that position.

        Raises:
            ValueError: A malformed generator, sign or name; nothing is added.
            ResourceLimit: The extension reached its bounds.
        """
        self._require_usable()
        shape = _nested_shape(generators)
        if len(shape) != 3 or shape[1:] != (2 * self._k, 2 * self._k):
            raise ValueError("generators must have shape [r, 2k, 2k]")
        bounds = self._limits if limits is None else limits
        # Admit reading the new generators and signs, and the old and new
        # stacks held together while they are published, before anything is
        # materialized or copied.
        # The native extension copies the new rows again.
        entries = math.prod(shape)
        sign_entries = _sign_entries(signs, shape[0], 2 * self._k) if signs is not None else 0
        reading = _input_bytes(generators, entries) + _input_bytes(signs, sign_entries)
        _admit_owned_bytes(bounds.memory_budget_mb, reading + 2 * self._owned_bytes() + 2 * (entries + sign_entries))
        source = np.asarray(generators)
        if source.ndim != 3 or source.shape[1:] != (2 * self._k, 2 * self._k):
            raise ValueError("generators must have shape [r, 2k, 2k]")
        arr = _binary(source, "generators")
        del source  # a converted sequence is released once its byte copy exists
        new_signs = self._coerce_signs(signs, (arr.shape[0], 2 * self._k))
        budget = _time_limit(bounds.seconds)
        started = time.monotonic()
        # Concurrent extensions would otherwise name their generators from the
        # same current names and publish them out of chain order.
        if not self._extend_lock.acquire(timeout=min(budget, threading.TIMEOUT_MAX)):
            raise ResourceLimit("time limit reached while waiting for a concurrent extension")
        try:
            self._require_usable()
            # Everything the publication stores is built before the chain
            # changes: a failure here leaves the group as it was.
            added = arr.nbytes + (0 if new_signs is None else new_signs.nbytes)
            # Admitted again under the lock, against the stacks a concurrent extension may just have published: the
            # current stacks, the new rows, the published stacks built from them and the native copy of the rows.
            native_limits = bounds.as_native(self._k, reserved_bytes=2 * (self._owned_bytes() + added) + added)
            new_ids = self._extension_ids(arr.shape[0], generator_ids)
            published_ids = (*self.generator_ids, *new_ids)
            published = np.concatenate([self._generators, arr])
            published_signs = (
                self._signs if self._signs is None or new_signs is None else np.concatenate([self._signs, new_signs])
            )
            left = budget - (time.monotonic() - started)
            if left <= 0:
                raise ResourceLimit("time limit reached while waiting for a concurrent extension")
            native_limits["seconds"] = min(native_limits["seconds"], left)
            try:
                self._group.extend(arr, new_signs, native_limits)
            except (ValueError, TypeError):
                raise  # refused before the chain changed
            except _native().ResourceLimit as exc:
                if not self._group.usable:
                    self._invalidate()
                raise _stopped(_native(), exc) from None
            except BaseException:
                self._invalidate()  # the chain may hold generators that cannot be named
                raise
            try:
                statistics = dict(self._group.statistics())
                with self._published:
                    self.generator_ids = published_ids
                    self._generators = published
                    self._signs = published_signs
                    self._statistics = statistics
                    self._published.notify_all()
            except BaseException:
                # The chain holds generators whose names cannot be published.
                self._invalidate()
                raise
        finally:
            self._extend_lock.release()

    def _invalidate(self) -> None:
        """Mark the group unusable and wake every query waiting for a publication."""
        with self._published:
            self._usable = False
            self._published.notify_all()

    def _owned_bytes(self) -> int:
        """Bytes of the dense generator and sign arrays the wrapper keeps beside the native chain."""
        return int(self._generators.nbytes) + (0 if self._signs is None else int(self._signs.nbytes))

    def _generator_ids_naming(self, count: int, deadline: float) -> tuple[str, ...]:
        """The generator names once at least `count` generators are published, by the `deadline` (monotonic).

        A query's word can name a generator the native chain holds but whose
        extension has not yet published its name; the wait ends when it
        publishes, when its publication fails (the group is then unusable) or
        at the query's deadline (`ResourceLimit`, as a native time limit).
        """
        ids = self.generator_ids
        if len(ids) >= count:
            return ids
        with self._published:
            self._published.wait_for(
                lambda: len(self.generator_ids) >= count or not self._usable,
                timeout=min(max(0.0, deadline - time.monotonic()), threading.TIMEOUT_MAX),
            )
            ids = self.generator_ids
        if len(ids) >= count:
            return ids
        self._require_usable()
        raise ResourceLimit("time limit reached before a verdict")

    def _extension_ids(self, count: int, generator_ids: Sequence[str] | None) -> tuple[str, ...]:
        """Names for `count` new generators, distinct from every current name."""
        used = set(self.generator_ids)
        if generator_ids is not None:
            ids = tuple(generator_ids)
            if (
                len(ids) != count
                or len(set(ids)) != count
                or any(not isinstance(x, str) or not x for x in ids)
                or used.intersection(ids)
            ):
                raise ValueError("generator_ids must be distinct new non-empty strings, one per generator")
            return ids
        out: list[str] = []
        candidate = len(self.generator_ids)
        for _ in range(count):
            while str(candidate) in used:
                candidate += 1
            out.append(str(candidate))
            used.add(str(candidate))
            candidate += 1
        return tuple(out)

    # -- construction helpers -------------------------------------------------

    @classmethod
    def from_logical_actions(
        cls,
        payload: Mapping[str, Any],
        *,
        phase: str = "symplectic",
        signs: object | None = None,
        limits: Limits = _DEFAULT_LIMITS,
        logical_basis: object | None = None,
        logical_basis_signs: object | None = None,
        discovery_complete: bool = False,
    ) -> LogicalGroup:
        """Build the group from a structured conversion payload.

        `payload` is the output of `logical_actions_from_automorphisms`
        (or `run_automorphism_actions_native`): each generator must carry `uact` and
        pass its symplectic and sign checks; anything else raises. Generators
        are named by their `index`. A supplied or payload `logical_basis`
        is validated and fingerprinted.
        Signed ingestion also requires its basis signs and explicit generator
        image signs. Producer receipts must come from a trusted conversion.
        """
        if not isinstance(payload, Mapping) or not isinstance(payload.get("generators"), list):
            raise ValueError("expected a structured payload with a generators list")
        if str(payload.get("status", "ok")).lower() != "ok":
            raise ValueError("the conversion payload did not finish with status ok")
        if "generator_count" in payload and _index(payload["generator_count"], "generator_count", 0, 2**63 - 1) != len(
            payload["generators"]
        ):
            raise ValueError("generator_count disagrees with the supplied records")
        matrices: list[np.ndarray] = []
        ids: list[str] = []
        width: int | None = None
        for position, item in enumerate(payload["generators"]):
            if not isinstance(item, dict):
                raise ValueError(f"malformed generator {position}")
            valid, reason = automorphism_generator_is_valid(item, check_logical=False)
            if not valid:
                raise ValueError(f"generator {position} failed its exact checks: {reason}")
            if item.get("uact") is None:
                raise ValueError(f"generator {position} has no logical action")
            raw = item["uact"]
            mat = (
                np.zeros((0, 0), np.uint8)
                if payload.get("k") == 0 and isinstance(raw, list) and not raw
                else _binary(raw, "uact")
            )
            if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] % 2:
                raise ValueError(f"generator {position} logical action must be a square [2k, 2k] matrix")
            if width is None:
                width = int(mat.shape[0])
            elif int(mat.shape[0]) != width:
                raise ValueError("generators disagree on the logical qubit count")
            matrices.append(mat)
            ids.append(str(item.get("index", position)))
        if width is None:
            k_value = payload.get("k")
            if k_value is None:
                raise ValueError("an empty payload needs k")
            width = 2 * _index(k_value, "k", 0, 1024)
        elif "k" in payload and 2 * _index(payload["k"], "k", 0, 1024) != width:
            raise ValueError("payload k disagrees with the logical actions")
        stack = np.array(matrices, dtype=np.uint8) if matrices else np.zeros((0, width, width), np.uint8)
        basis = payload.get("logical_basis") if logical_basis is None else logical_basis
        basis_signs = payload.get("logical_basis_signs") if logical_basis_signs is None else logical_basis_signs
        if (
            logical_basis is not None
            and payload.get("logical_basis") is not None
            and not np.array_equal(
                _binary(payload["logical_basis"], "logical_basis"), _binary(logical_basis, "logical_basis")
            )
        ):
            raise ValueError("logical_basis disagrees with the payload")
        if (
            logical_basis_signs is not None
            and payload.get("logical_basis_signs") is not None
            and not np.array_equal(
                _binary(payload["logical_basis_signs"], "logical_basis_signs"),
                _binary(logical_basis_signs, "logical_basis_signs"),
            )
        ):
            raise ValueError("logical_basis_signs disagrees with the payload")
        group = cls(
            stack,
            k=width // 2,
            phase=phase,
            signs=signs,
            generator_ids=ids,
            limits=limits,
            discovery_complete=discovery_complete,
        )
        group._bind_basis(basis, basis_signs, required=phase == "signed")
        return group

    def _bind_basis(self, basis: object | None, signs: object | None, *, required: bool = False) -> None:
        if basis is None:
            if required or signs is not None:
                raise ValueError("signed payload ingestion requires logical_basis and logical_basis_signs")
            return
        from .._linalg.gf2_matmul import gf2_matmul

        rows = _binary(basis, "logical_basis")
        if rows.ndim != 2 or rows.shape[0] != 2 * self._k or rows.shape[1] % 2:
            raise ValueError("logical_basis must have shape [2k, 2n]")
        n = rows.shape[1] // 2
        dual = np.concatenate([rows[:, n:], rows[:, :n]], axis=1)
        if not np.array_equal(gf2_matmul(dual, rows.T), omega_matrix(self._k)):
            raise ValueError("logical_basis must have canonical [LX; LZ] commutation")
        if signs is not None:
            signs = _binary(signs, "logical_basis_signs")
            if signs.shape != (2 * self._k,):
                raise ValueError("logical_basis_signs must have length 2k")
            signs = signs[None, :]
        sign_rows = self._coerce_signs(signs, (1, 2 * self._k))
        self._logical_basis = rows
        self._logical_basis_signs = None if sign_rows is None else sign_rows[0]
        digest = hashlib.sha256(json.dumps([list(rows.shape), self.phase]).encode())
        digest.update(rows.tobytes())
        if self._logical_basis_signs is not None:
            digest.update(self._logical_basis_signs.tobytes())
        self.basis_fingerprint = digest.hexdigest()

    # -- properties -----------------------------------------------------------

    @property
    def logical_basis(self) -> np.ndarray | None:
        """Copy of the final supplied physical Pauli basis, when recorded."""
        return None if self._logical_basis is None else self._logical_basis.copy()

    @property
    def logical_basis_signs(self) -> np.ndarray | None:
        """Copy of signed basis signs, when recorded."""
        return None if self._logical_basis_signs is None else self._logical_basis_signs.copy()

    @property
    def discovery_complete(self) -> bool:
        """Caller-supplied discovery certificate; separate from exact subgroup compilation."""
        return self._discovery_complete

    @property
    def k(self) -> int:
        """Number of logical qubits."""
        return self._k

    @property
    def phase(self) -> str:
        """`"symplectic"` (modulo logical Paulis) or `"signed"` (modulo global phase)."""
        return self._phase

    @property
    def order(self) -> int:
        """Exact order of the group generated by the supplied generators."""
        self._require_usable()
        return int(self._statistics["order_decimal"])

    @property
    def generator_count(self) -> int:
        """Number of supplied generators (before duplicate removal)."""
        return int(self._generators.shape[0])

    @property
    def generators(self) -> np.ndarray:
        """Copy of the supplied `[r, 2k, 2k]` generator stack."""
        return self._generators.copy()

    @property
    def is_full_clifford_group(self) -> bool:
        """True when the group is all of `Sp(2k, 2)` (symplectic mode only)."""
        self._require_usable()
        return self._phase == "symplectic" and self.order == full_clifford_order(self._k)

    @property
    def is_abelian(self) -> bool:
        """True when generators commute, including Pauli signs in signed mode."""
        self._require_usable()
        try:
            return bool(self._group.is_abelian(_time_limit(self._limits.seconds)))
        except _native().ResourceLimit as exc:
            raise ResourceLimit(str(exc)) from None

    def statistics(self) -> dict[str, Any]:
        """Chain statistics: orbit lengths (in the chain's base order), strong generators, passes, work counters."""
        self._require_usable()
        return copy.deepcopy(self._statistics)

    # -- queries --------------------------------------------------------------

    def _coerce_signs(self, value: object | None, shape: tuple[int, int]) -> np.ndarray | None:
        if self._phase == "symplectic":
            if value is not None:
                raise ValueError("symplectic mode rejects signs; use phase='signed'")
            return None
        if value is None:
            if shape[0] == 0 or shape[1] == 0:
                return np.zeros(shape, dtype=np.uint8)
            raise ValueError("signed mode requires the sign of every basis-Pauli image")
        arr = _binary(value, "signs")
        if arr.shape != shape:
            raise ValueError(f"signs must have shape {shape}")
        return arr

    def membership_many(
        self,
        targets: object,
        *,
        signs: object | None = None,
        with_word: bool = True,
        verify: bool = True,
        max_certificate_nodes: int = 100_000,
        seconds: float | None = None,
        threads: int = 1,
    ) -> list[Membership]:
        """Query a `[q, 2k, 2k]` stack, sharing one chain and one deadline.

        `threads>1` uses OpenMP workers for independent targets. Results keep
        input order. The default avoids team overhead for small batches.
        `seconds` (default `None`) bounds the batch; the call deadline
        caps it; without either a batch runs to completion (one sift
        is at most `2k` products per target).
        """
        if type(with_word) is not bool or type(verify) is not bool:
            raise TypeError("with_word and verify must be booleans")
        self._require_usable()
        max_certificate_nodes = _index(max_certificate_nodes, "max_certificate_nodes", 1, 2**32 - 1)
        seconds = _time_limit(seconds)
        deadline = time.monotonic() + seconds
        threads = _index(threads, "threads", 1, 1024)
        arr = _binary(targets, "targets")
        if arr.ndim != 3 or arr.shape[1:] != (2 * self._k, 2 * self._k):
            raise ValueError("targets must have shape [q, 2k, 2k]")
        sign_rows = self._coerce_signs(signs, (arr.shape[0], 2 * self._k))
        native = _native()
        try:
            raw = self._group.membership(arr, sign_rows, with_word, verify, max_certificate_nodes, seconds, threads)
        except native.ResourceLimit as exc:
            raise ResourceLimit(str(exc)) from None
        named = max(
            (node[1] + 1 for item in raw if item["word"] is not None for node in item["word"]["nodes"] if node[0] == 1),
            default=0,
        )
        generator_ids = self._generator_ids_naming(named, deadline)
        out: list[Membership] = []
        for item in raw:
            word_payload = item["word"]
            word = (
                None
                if word_payload is None
                else Word._from_native(
                    tuple(tuple(node) for node in word_payload["nodes"]), int(word_payload["root"]), generator_ids
                )
            )
            out.append(Membership(bool(item["member"]), word, bool(item["word_verified"]), item["failure_level"]))
        return out

    def membership(self, target: object, *, signs: object | None = None, **kwargs: Any) -> Membership:
        """Decide membership of one `[2k, 2k]` target; see `membership_many`."""
        # Add the batch dimension as a view. membership_many validates and snapshots both inputs.
        arr = np.asarray(target)
        if arr.shape != (2 * self._k, 2 * self._k):
            raise ValueError("target must have shape [2k, 2k]")
        sign_row = None
        if signs is not None:
            sign_row = np.asarray(signs)
            if sign_row.shape != (2 * self._k,):
                raise ValueError("signs must have length 2k")
            sign_row = sign_row[None, :]
        return self.membership_many(arr[None, :, :], signs=sign_row, **kwargs)[0]

    def contains(self, target: object, *, signs: object | None = None, **kwargs: Any) -> bool:
        """Exact yes/no without building a word."""
        return self.membership(target, signs=signs, with_word=False, **kwargs).member

    def elements(self, limit: int = 1_000_000, seconds: float | None = None) -> np.ndarray:
        """Every element as `[order, 2k, 2k]` in symplectic mode or flattened `[order, (2k)^2 + 2k]` in signed mode.

        Raises `ResourceLimit` when the group has more than `limit` elements.
        """
        self._require_usable()
        limit = _index(limit, "limit", 1, 2**63 - 1)
        sec = _time_limit(self._limits.seconds if seconds is None else _seconds(seconds))
        if self.order > limit:
            raise ResourceLimit(f"group has {self.order} elements, more than the limit {limit}")
        try:
            count, blob = self._group.elements(limit, sec)
        except _native().ResourceLimit as exc:
            raise ResourceLimit(str(exc)) from None
        d = 2 * self._k
        row_bytes = d * d + (d if self._phase == "signed" else 0)
        flat = np.frombuffer(blob, dtype=np.uint8)
        if count * row_bytes != flat.size:
            raise RuntimeError("element enumeration returned an inconsistent buffer")
        if self._phase == "signed":
            return flat.reshape(count, row_bytes).copy()
        return flat.reshape(count, d, d).copy()

    def element_orders(self, limit: int = 10_000, seconds: float | None = None) -> dict[int, int]:
        """Histogram `{element order: count}` for groups of at most `limit` elements.

        Symplectic mode only, computed natively: each element's powers are
        composed until the identity. `seconds` bounds the wall time
        (`ResourceLimit` past it); `None` uses the group's own time limit.
        """
        self._require_usable()
        limit = _index(limit, "limit", 1, 2**63 - 1)
        if self._phase != "symplectic":
            raise ValueError("element orders are computed in symplectic mode")
        if self.order > limit:
            raise ResourceLimit(f"group has {self.order} elements, more than the limit {limit}")
        budget = _time_limit(self._limits.seconds if seconds is None else _seconds(seconds))
        try:
            histogram = self._group.element_orders(limit, budget)
        except _native().ResourceLimit as exc:
            raise ResourceLimit("element-order analysis timeout") from exc
        return {int(order): int(count) for order, count in sorted(histogram.items())}

    def standard_gates(self, names: Iterable[str] | None = None, **kwargs: Any) -> StandardGateReport:
        """Report which standard logical gates the group contains, with a word for each.

        `names` selects gates from `standard_logical_gates`; by default
        all of them are tested in bounded batches sharing one query deadline.
        """
        self._require_usable()
        if self._phase != "symplectic":
            raise ValueError("standard-gate analysis runs in symplectic mode")
        if kwargs.get("with_word", True) is not True:
            raise ValueError("standard_gates reports generator words; use membership_many for decision-only queries")
        selected = iter(_standard_gate_names(self._k) if names is None else (str(n) for n in names))
        seconds = _time_limit(kwargs.pop("seconds", None))
        started = time.monotonic()
        # Bound the dense target batch to 8 MiB, even when every pair is requested.
        batch_size = _membership_batch_size(self._k)
        words: dict[str, list[tuple[str, int]] | None] = {}
        unexpanded: list[str] = []
        while batch := list(islice(selected, batch_size)):
            targets = np.empty((len(batch), 2 * self._k, 2 * self._k), dtype=np.uint8)
            for idx, name in enumerate(batch):
                targets[idx] = _standard_gate(self._k, name)
            remaining = seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise ResourceLimit("standard-gate query batch timeout")
            answers = self.membership_many(targets, seconds=remaining, **kwargs)
            for name, answer in zip(batch, answers, strict=True):
                words[name] = None
                if answer.member and answer.word is not None:
                    try:
                        words[name] = answer.word.runs()
                    except ResourceLimit:
                        unexpanded.append(name)
        return StandardGateReport(
            k=self._k,
            order=self.order,
            full_clifford_group=self.is_full_clifford_group,
            gates=words,
            unexpanded=tuple(unexpanded),
        )

    def describe(self, element_limit: int = 10_000, seconds: float | None = None) -> dict[str, Any]:
        """Order, abelian flag, full-Clifford flag and (for small groups) the element-order profile.

        The profile is computed for at most `element_limit` elements whose
        dense matrices fit in 64 MiB, within `seconds` when given.
        """
        out: dict[str, Any] = {
            "k": self._k,
            "phase": self._phase,
            "order": self.order,
            "generator_count": self.generator_count,
            "abelian": self.is_abelian,
            "full_clifford_group": self.is_full_clifford_group,
            "full_clifford_order": full_clifford_order(self._k),
        }
        if self._phase == "symplectic" and self.order <= element_limit and self.order * 4 * self._k**2 <= 1 << 26:
            profile = self.element_orders(element_limit, seconds=seconds)
            out["element_orders"] = profile
            out["exponent"] = math.lcm(*profile) if profile else 1
        return out
