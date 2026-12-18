"""Status check shared by native-binding payload consumers."""

from __future__ import annotations


def require_ok_payload(payload: dict[str, object], *, command: str) -> dict[str, object]:
    """Return `payload` when it reports success, otherwise raise RuntimeError.

    Args:
        payload: JSON-like helper payload with a `status` field.
        command: Human-readable command name included in failures.

    Returns:
        The original payload, unchanged, when `status == "ok"`.

    Raises:
        RuntimeError: If the payload reports an error or omits the success status.

    Example:
        >>> require_ok_payload({"status": "ok", "order": 2}, command="automorphisms")["order"]
        2
    """
    if str(payload.get("status", "")) != "ok":
        message = payload.get("message")
        if isinstance(message, str) and message:
            hint = (
                "; raise memory_budget_mb (an engine option) or lower threads"
                if "memory" in message and "memory_budget_mb" not in message
                else ""
            )
            raise RuntimeError(f"status!=ok for {command}: {message}{hint}")
        raise RuntimeError(f"status!=ok for {command}; payload={payload}")
    return payload


__all__ = ["require_ok_payload"]
