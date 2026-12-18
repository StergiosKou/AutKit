"""Validated, staged persistence for finalized invariant rows."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from ..runtime._artifact_io import promote_staged, stage_output
from .completion import VerifiedInvariantSet
from .plan import SearchPlan


@dataclass(frozen=True, slots=True)
class StagedStore:
    """A temporary store in the destination directory for atomic promotion."""

    destination: Path
    temporary: Path

    @classmethod
    def create(cls, destination: str | Path) -> StagedStore:
        """Reserve a temporary sibling (`stage_output`) for one destination."""
        target = Path(destination)
        return cls(destination=target, temporary=stage_output(target))

    def discard(self) -> None:
        """Remove the temporary artifact if it still exists."""
        self.temporary.unlink(missing_ok=True)


def _canonical_destination(path: str | Path) -> Path:
    """The file a rename to `path` replaces.

    The parent directory is resolved (`..` and symlinks included), as the
    rename resolves it; the final component is kept, since a rename replaces
    a symlink there rather than its target.
    """
    target = Path(path).absolute()
    return target.parent.resolve() / target.name


def _require_distinct_destinations(paths: list[str | Path]) -> None:
    canonical = [_canonical_destination(path) for path in paths]
    if len(set(canonical)) != len(canonical):
        raise ValueError("persistence output and vector dump paths must be distinct")


def _promote_staged(staged_items: tuple[StagedStore, ...]) -> None:
    """Promote staged siblings in order.

    Each promotion is one atomic rename. When a later one fails, the files
    already promoted stay published (each is complete); the caller discards
    the remaining stages.
    """
    _require_distinct_destinations([item.destination for item in staged_items])
    for item in staged_items:
        promote_staged(item.temporary, item.destination)


class PublicationBoundary:
    """Holds the stores staged by the calls inside it until its owner commits.

    The outermost boundary promotes them; an inner boundary hands them to the
    enclosing one. Leaving a boundary without committing discards what it
    holds, so only a committed result leaves a store behind.
    """

    def __init__(self, outer: PublicationBoundary | None) -> None:
        self._outer = outer
        self._held: list[StagedStore] = []

    def commit(self) -> None:
        """Promote the held stores, or hand them to the enclosing boundary."""
        held, self._held = self._held, []
        if self._outer is not None:
            self._outer._held.extend(held)
            return
        try:
            _promote_staged(tuple(held))
        except BaseException:
            for staged in held:
                staged.discard()
            raise

    def abort(self) -> None:
        """Discard every held store."""
        held, self._held = self._held, []
        for staged in held:
            staged.discard()


_BOUNDARY: ContextVar[PublicationBoundary | None] = ContextVar("autkit_publication_boundary", default=None)


@contextmanager
def publication_boundary() -> Iterator[PublicationBoundary]:
    """Open a boundary that holds staged stores until `PublicationBoundary.commit`."""
    boundary = PublicationBoundary(_BOUNDARY.get())
    token = _BOUNDARY.set(boundary)
    try:
        yield boundary
    finally:
        _BOUNDARY.reset(token)
        boundary.abort()


@contextmanager
def staged_store_write(destination: str | Path, *, append: bool = False) -> Iterator[Path]:
    """Yield a temporary path to write the store `destination` to, then publish it.

    `append` starts the temporary file as a copy of an existing destination.
    Inside a `publication_boundary` the store waits for the boundary's commit;
    outside one it is promoted when the block ends. A failed write discards it.
    """
    staged = StagedStore.create(destination)
    try:
        if append and staged.destination.is_file():
            shutil.copy2(staged.destination, staged.temporary)
        else:
            staged.temporary.unlink()
        yield staged.temporary
        if not staged.temporary.is_file():
            raise RuntimeError("store writer did not create the staged artifact")
        boundary = _BOUNDARY.get()
        if boundary is not None:
            boundary._held.append(staged)
        else:
            _promote_staged((staged,))
    except BaseException:
        staged.discard()
        raise


def persist_verified_invariants(
    plan: SearchPlan,
    invariants: VerifiedInvariantSet,
    *,
    writer: Callable[[Path, VerifiedInvariantSet], None] | None = None,
    dump_writer: Callable[[Path, VerifiedInvariantSet], None] | None = None,
    seed_output_from_existing: bool = False,
    feed: VerifiedInvariantSet | None = None,
) -> None:
    """Write finalized artifacts to temporary siblings, then promote them.

    Inside a `publication_boundary` the store waits for the boundary's
    commit; the vector dump, the call's row transport, is promoted at once.
    An in-process dump sink (`plan.output.dump_vectors_sink`) receives the
    rows directly, with no file. `feed` is the call's own row set when the
    store holds more (an append); the sink receives it.

    `seed_output_from_existing` is reserved for writers that append directly
    to the staged archive themselves. Normal low-weight append paths have
    already loaded, merged, and re-verified the existing store rows, so copying
    the whole destination before their overwrite would only add I/O and peak
    disk use.
    """
    output_path = plan.output.output_path
    dump_path = plan.output.dump_vectors_path
    if plan.output.dump_vectors_sink is not None:
        target = invariants if feed is None else feed
        plan.output.dump_vectors_sink.rows = target.rows
        plan.output.dump_vectors_sink.auxiliary_rows = target.auxiliary_rows
    staged_artifacts: list[StagedStore] = []
    if output_path is not None and dump_path is not None:
        _require_distinct_destinations([output_path, dump_path])
    try:
        if output_path is not None:
            if writer is None:
                raise RuntimeError("codeword output requested without a store writer")
            staged = StagedStore.create(output_path)
            staged_artifacts.append(staged)
            if seed_output_from_existing and bool(plan.output.append) and staged.destination.is_file():
                shutil.copy2(staged.destination, staged.temporary)
            else:
                staged.temporary.unlink()
            writer(staged.temporary, invariants)
            if not staged.temporary.is_file():
                raise RuntimeError("store writer did not create the staged artifact")

        if dump_path is not None:
            if dump_writer is None:
                raise RuntimeError("vector dump requested without a dump writer")
            staged_dump = StagedStore.create(dump_path)
            staged_artifacts.append(staged_dump)
            staged_dump.temporary.unlink()
            dump_writer(staged_dump.temporary, invariants)
            if not staged_dump.temporary.is_file():
                raise RuntimeError("dump writer did not create the staged artifact")
        boundary = _BOUNDARY.get()
        if boundary is not None and output_path is not None:
            _promote_staged(tuple(staged_artifacts[1:]))
            boundary._held.append(staged_artifacts[0])
        else:
            _promote_staged(tuple(staged_artifacts))
    except BaseException:
        for staged_artifact in staged_artifacts:
            staged_artifact.discard()
        raise


__all__ = [
    "PublicationBoundary",
    "publication_boundary",
    "StagedStore",
    "persist_verified_invariants",
    "staged_store_write",
]
