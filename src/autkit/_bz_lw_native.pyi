"""Typed surface for the Brouwer-Zimmermann low-weight nanobind extension."""

from __future__ import annotations

from typing import Any

import numpy.typing as npt

def run_bz_low_weight(
    words: npt.NDArray[Any],
    cols: int,
    *,
    threads: int = ...,
    memory_budget_mb: int = ...,
    timeout_sec: float = ...,
    class_count: int = ...,
    max_combinations: int = ...,
    stop_when_infeasible: bool = ...,
    image_generators: list[list[int]] = ...,
    min_target_weight: int = ...,
    infeasible_factor: float = ...,
) -> tuple[dict[str, Any], npt.NDArray[Any]]:
    """Certify the lightest weight classes of the rowspace of packed rows.

    Args:
        words: C-contiguous `(rows, ceil(cols / 64))` uint64 packed rows.
        cols: Column count of the packed rows.
        threads: Worker ceiling; 0 uses available CPUs and -1 every hardware thread.
        memory_budget_mb: Memory budget; 0 uses the default safety cap.
        timeout_sec: Wall-clock cutoff; 0 is unbounded.
        class_count: Lightest classes to certify; 0 certifies through the rank frontier.
        max_combinations: Enumerated-combination cap; 0 is unbounded.
        stop_when_infeasible: Stop once the projected enumeration needs more than `infeasible_factor`
            times what is left: the time left under `timeout_sec`, the combinations left under
            `max_combinations` (the same on every machine and at every load).
        image_generators: Column permutations that are code automorphisms (checked by the caller);
            images of the information sets under them join the bound when that is cheaper.
        min_target_weight: Certify every class up to at least this weight.
        infeasible_factor: The multiple of the time left that `stop_when_infeasible` allows (default 2);
            positive and finite.

    Returns:
        `(payload, rows)`: the JSON payload with `bz_certified`, the information
        sets, message weights and bound, and the rows as a read-only
        `(count, words)` uint64 array ordered by weight.
    """
    ...

def count_codeword_weights(
    words: npt.NDArray[Any],
    cols: int,
    *,
    threads: int = ...,
    memory_budget_mb: int = ...,
    timeout_sec: float = ...,
    stop_when_infeasible: bool = ...,
    pauli: bool = ...,
    collect_weight: int = ...,
    max_collect_rows: int = ...,
) -> tuple[dict[str, Any], npt.NDArray[Any]]:
    """Count the weights of every codeword of the rowspace of independent packed rows.

    Args:
        words: C-contiguous `(rows, ceil(cols / 64))` uint64 packed independent rows.
        cols: Column count of the packed rows.
        threads: Worker ceiling; 0 uses available CPUs and -1 every hardware thread.
        memory_budget_mb: Memory budget; 0 uses the default safety cap.
        timeout_sec: Wall-clock cutoff; 0 is unbounded.
        stop_when_infeasible: Stop once the walk left needs more than twice the time left.
        pauli: Rows are `[X|Z]` and the weight counts qubits where X or Z is set.
        collect_weight: Also return the codewords of weight 1..collect_weight; negative returns none.
        max_collect_rows: Most rows collected; past it none are returned.

    Returns:
        `(payload, rows)`: the JSON payload with `status` and `counts` (index =
        weight) when complete, and the collected rows as a read-only
        `(count, words)` uint64 array ordered by weight.
    """
    ...
