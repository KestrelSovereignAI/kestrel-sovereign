"""Abstract sandbox backend.

A backend is the only object in the feature that actually touches the
operating system. Filesystem ops always happen on the host — that is the
whole point — so the backend split is really about *shell exec*: the
Docker backend ships shell into a per-call container reusing the existing
``ComputeFeature`` executor, while the local backend runs the command
directly on the host. The host route requires a second, explicit
constitutional grant.

Path safety and policy decisions are the caller's responsibility. By the
time the backend is invoked, the path has already been resolved and
matched against the allow/deny lists.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable

from kestrel_sovereign._async_ownership import (
    await_owned_task,
    raise_owned_outcome,
    run_blocking_operation,
)

from ..capture import discard, open_stream

logger = logging.getLogger(__name__)


class CapabilityBlocked(Exception):
    """Raised when a tool call cannot proceed because a gate refused it.

    The ``gate`` attribute names which gate refused: one of
    ``"privacy"``, ``"constitution"``, ``"approval"``, or ``"policy"``.
    """

    def __init__(self, gate: str, message: str):
        self.gate = gate
        super().__init__(f"{gate}: {message}")


@dataclass(frozen=True)
class DirEntry:
    """One row in a directory listing."""

    name: str
    is_dir: bool
    is_symlink: bool
    size: int  # 0 for directories
    mtime: float


@dataclass(frozen=True)
class CaptureTarget:
    """Where a run's output should be written instead of returned inline.

    The governed ``shell`` surface has no shell, so ``> review.txt`` is a
    literal argv token rather than a redirect (#3129/#3130) and there is no
    way for a caller to ask for one. A long review therefore had to come back
    through the tool result, which is capped — and a review truncated
    mid-argument still ends in something that reads like a verdict (#3243).

    A capture is the redirect the caller cannot write, performed by the
    backend on the caller's behalf. The paths are chosen by the runtime, not
    by the agent: this is deliberately NOT a general write primitive, so it
    grants no filesystem reach the shell tool did not already have.
    """

    stdout_path: Path
    stderr_path: Path


@dataclass(frozen=True)
class CompletedRun:
    """Result of a shell exec.

    ``truncated_*`` and ``timed_out`` are claims about *this result's
    completeness*, and every backend must set them honestly: a caller cannot
    tell a whole answer from a clipped one by looking at the text, which is
    the entire failure mode #3243 exists to close.

    ``stdout_path``/``stderr_path`` are set when a :class:`CaptureTarget` was
    given, and name files holding the run's complete output. With a capture
    the files are the output of record and ``truncated_*`` speak for them;
    ``stdout``/``stderr`` are then at most a bounded copy (empty on the local
    backend, the executor's clipped copy on the docker one) and are never
    what a caller should read as the run's output.
    """

    argv: list[str]
    returncode: int
    stdout: str
    stderr: str
    duration_ms: int
    truncated_stdout: bool = False
    truncated_stderr: bool = False
    timed_out: bool = False
    stdout_path: str | None = None
    stderr_path: str | None = None
    # Where the command actually ran. A caller that named no cwd still ran
    # somewhere, and a capture that cannot say where is missing the fact its
    # manifest exists to record.
    cwd: str | None = None
    # Whether anything could still be writing to the output streams — the
    # capture, or the pipes an uncaptured run reads — when the backend stopped
    # reading them. Three states, because two would force a guess:
    # ``True`` writers remain, ``False`` verified none, ``None`` the platform
    # could not tell. ``None`` counts as incomplete for a capture — a
    # completeness claim this module cannot check is not one it may make.
    # ``True`` counts as incomplete with or without one.
    writers_remaining: "bool | None" = False


class SandboxBackend(ABC):
    """Abstract over the OS-touching layer."""

    #: Whether ``exec`` can run anything. The ``shell`` gate refuses a
    #: backend without it before the approval queue is asked.
    supports_exec: bool = True

    @property
    @abstractmethod
    def name(self) -> str:
        """One-word identifier — ``"docker"``, ``"local"`` or ``"none"``."""

    @abstractmethod
    async def read(self, path: Path, *, max_bytes: int) -> bytes:
        """Read up to ``max_bytes`` from ``path``."""

    @abstractmethod
    async def write(self, path: Path, data: bytes) -> int:
        """Write ``data`` to ``path``, creating parents as needed. Returns bytes written."""

    @abstractmethod
    async def list(self, path: Path) -> list[DirEntry]:
        """Return entries at ``path`` (non-recursive)."""

    @abstractmethod
    async def exec(
        self,
        argv: list[str],
        *,
        cwd: Path | None,
        env: dict[str, str] | None,
        timeout: int,
        capture: "CaptureTarget | None" = None,
    ) -> CompletedRun:
        """Run ``argv`` and return its result.

        When ``capture`` is given the backend writes the run's output to
        those paths and sets ``stdout_path``/``stderr_path`` on the result.
        A backend that cannot capture without losing output must still say
        so through ``truncated_stdout``/``truncated_stderr`` rather than
        returning a clipped file as though it were whole.
        """

    async def shutdown(self) -> None:
        """Optional cleanup. Default: no-op."""


# === Shared host-FS implementation ============================================


async def host_read(path: Path, max_bytes: int) -> bytes:
    def _read() -> bytes:
        with open(path, "rb") as f:
            return f.read(max_bytes)

    return await asyncio.to_thread(_read)


async def host_write(path: Path, data: bytes) -> int:
    def _write() -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            return f.write(data)

    return await asyncio.to_thread(_write)


async def host_list(path: Path) -> list[DirEntry]:
    def _list() -> list[DirEntry]:
        entries: list[DirEntry] = []
        with os_scandir(path) as it:
            for de in it:
                try:
                    st = de.stat(follow_symlinks=False)
                    entries.append(
                        DirEntry(
                            name=de.name,
                            is_dir=de.is_dir(follow_symlinks=False),
                            is_symlink=de.is_symlink(),
                            size=0 if de.is_dir(follow_symlinks=False) else st.st_size,
                            mtime=st.st_mtime,
                        )
                    )
                except OSError:
                    continue
        entries.sort(key=lambda e: (not e.is_dir, e.name.lower()))
        return entries

    return await asyncio.to_thread(_list)


def os_scandir(path):
    """Indirection so tests can monkeypatch."""
    import os as _os

    return _os.scandir(path)


# === Shared capture-file handling ============================================


def open_capture(capture: CaptureTarget) -> tuple[BinaryIO, BinaryIO]:
    """Open both capture files for writing, owner-only, creating parents.

    Opened ``wb`` rather than appended: a capture path names one run's
    output, and a stale body under a fresh run's manifest would read as that
    run's output. If the second open fails the first handle is closed, so a
    failure leaves nothing open.
    """
    out_fh = open_stream(capture.stdout_path)
    try:
        err_fh = open_stream(capture.stderr_path)
    except OSError:
        out_fh.close()
        raise
    return out_fh, err_fh


async def open_capture_owned(
    opener: Callable[[CaptureTarget], tuple[BinaryIO, BinaryIO]],
    capture: CaptureTarget,
) -> tuple[BinaryIO, BinaryIO]:
    """Run ``opener`` in a worker without orphaning what it opens.

    Cancelling the caller does not stop the thread. An open the caller
    stopped waiting for still creates both files, and then nothing closes
    them or removes them: the run never reaches the manifest that would let
    pruning retire them (#3512). So the open is awaited to its end whatever
    happens to the caller, and a caller cancelled meanwhile has the files
    closed and removed before the cancellation goes on. Any other outcome is
    the opener's own, returned or raised.
    """
    outcome = await await_owned_task(
        asyncio.create_task(asyncio.to_thread(opener, capture))
    )
    if outcome.cancellation is not None:
        # Also when the open failed: a first file opened before the second
        # failed is closed by the opener and still on disk.
        await run_blocking_operation(
            discard_capture, capture, *(outcome.result or ())
        )
    return raise_owned_outcome(outcome, operation="opening a capture")


def discard_capture(capture: CaptureTarget, *handles: BinaryIO | None) -> None:
    """Close ``handles`` and remove the capture's files.

    For a run that ends without a result to name them: no ``docker`` to run,
    a cancellation, anything else ``exec`` raises. Pruning retires an
    artifact set by its manifest, and only a returned result gets one, so
    these files would otherwise be retired by nothing. On a host without
    Docker that was two more per call, forever; and since the output is
    streamed to disk (#3277), a cancelled long run left files as large as
    everything it printed (#3512).

    Synchronous; a caller on the event loop runs it in a worker, under
    :func:`~kestrel_sovereign._async_ownership.run_blocking_operation` so a
    second cancellation cannot stop it halfway. Closed before removal,
    because Windows refuses to unlink an open file. Best effort: a failure is
    logged, never raised, so the error or cancellation that ended the run is
    the one the caller sees.
    """
    for fh in handles:
        if fh is None:
            continue
        try:
            fh.close()
        except OSError as exc:
            logger.warning("could not close an unpublished capture file: %s", exc)
    discard((capture.stdout_path, capture.stderr_path))


async def close_capture(
    out_fh: BinaryIO | None, err_fh: BinaryIO | None
) -> dict[str, OSError]:
    """Close a capture's streams, returning each failed close by slot.

    A close flushes, and a flush can fail — a full disk surfaces here rather
    than at any write. Swallowing it would discard the buffered tail of a
    capture and call the file complete, so a failure is returned under
    ``"out"`` or ``"err"`` for the caller to report as lost output on that
    stream alone.

    Off the loop for the same reason the writes are: a close flushes, and a
    flush on a slow or full filesystem blocks everything else in the process —
    including the timeout that is supposed to bound the run.
    """
    errors: dict[str, OSError] = {}
    for slot, fh in (("out", out_fh), ("err", err_fh)):
        if fh is not None:
            try:
                await asyncio.to_thread(fh.close)
            except OSError as exc:  # pragma: no cover - disk-full path
                errors[slot] = exc
    return errors
