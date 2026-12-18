"""Shared exception machinery for detector-error-model resource limits."""

from __future__ import annotations


class _DemLimitError(RuntimeError):
    """Base carrying the stable machine-readable reason for a DEM refusal."""

    reason: str

    def __init__(self, reason: str, message: str) -> None:
        self.reason = str(reason)
        super().__init__(message)
