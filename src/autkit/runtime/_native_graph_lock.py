"""One solver lock shared by the separate native graph extensions.

Non-TLS nauty/Traces builds reuse mutable workspaces. Python owns the lock so
both extension DSOs serialize against the same object, including on loaders
that share the upstream archive's symbols. The bindings fetch it on every call.
"""

import os
from threading import Lock

_solver_lock = Lock()


def _before_fork() -> None:
    # Fork only when upstream solver workspaces are idle.
    _solver_lock.acquire()


def _after_fork_parent() -> None:
    _solver_lock.release()


def _after_fork_child() -> None:
    global _solver_lock
    _solver_lock = Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_parent,
        after_in_child=_after_fork_child,
    )
