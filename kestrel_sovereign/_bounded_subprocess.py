"""Bounded captured execution for async subprocesses.

The runner retains only the tail of each output stream while continuously
draining both pipes. Process launch and tree cleanup are delegated to the
private-group ownership contract in :mod:`kestrel_sovereign._async_process`.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from kestrel_sovereign._async_ownership import (
    await_owned_task,
    raise_owned_outcome,
)
from kestrel_sovereign._async_process import (
    DEFAULT_REAP_TIMEOUT_SECONDS,
    DEFAULT_TERMINATE_GRACE_SECONDS,
    _terminate_and_await,
    start_async_process,
)


DEFAULT_CAPTURE_LIMIT_BYTES = 1_048_576
_READ_CHUNK_BYTES = 65_536
_EXIT_POLL_SECONDS = 0.02
# How long the pipes get to reach EOF after the command itself exited, before
# whatever still holds them is swept with the rest of the process group.
_PIPE_GRACE_SECONDS = 0.5


@dataclass(frozen=True, slots=True)
class BoundedProcessResult:
    """Observed result from :func:`run_bounded_subprocess`.

    ``stdout`` and ``stderr`` contain at most ``max_output_bytes`` each. When
    a stream exceeds that cap, the runner keeps its tail while continuing to
    drain the pipe so a noisy child cannot deadlock on a full OS pipe.
    """

    argv: tuple[str, ...]
    returncode: int
    stdout: bytes
    stderr: bytes
    duration_ms: int
    timed_out: bool = False
    stdout_truncated: bool = False
    stderr_truncated: bool = False


async def _read_bounded_tail(
    stream: asyncio.StreamReader | None,
    limit: int,
) -> tuple[bytes, bool]:
    """Drain ``stream`` to EOF while retaining its final ``limit`` bytes."""

    if stream is None:
        return b"", False

    retained = bytearray()
    total = 0
    while chunk := await stream.read(_READ_CHUNK_BYTES):
        total += len(chunk)
        if limit == 0:
            continue
        if len(chunk) >= limit:
            retained[:] = chunk[-limit:]
            continue
        overflow = len(retained) + len(chunk) - limit
        if overflow > 0:
            del retained[:overflow]
        retained.extend(chunk)
    return bytes(retained), total > limit


async def _collect_process(
    proc: asyncio.subprocess.Process,
    capture_limit: int,
) -> tuple[int, bytes, bool, bytes, bool]:
    """Wait for ``proc`` and both pipe drains as one owned operation."""

    stdout_task = asyncio.create_task(
        _read_bounded_tail(proc.stdout, capture_limit),
        name=f"subprocess-{proc.pid}-stdout",
    )
    stderr_task = asyncio.create_task(
        _read_bounded_tail(proc.stderr, capture_limit),
        name=f"subprocess-{proc.pid}-stderr",
    )
    wait_task = asyncio.create_task(
        proc.wait(),
        name=f"subprocess-{proc.pid}-wait",
    )
    owned = (stdout_task, stderr_task, wait_task)
    try:
        (
            (stdout, stdout_truncated),
            (stderr, stderr_truncated),
            returncode,
        ) = await asyncio.gather(*owned)
        return returncode, stdout, stdout_truncated, stderr, stderr_truncated
    finally:
        for task in owned:
            if not task.done():
                task.cancel()
        await asyncio.gather(*owned, return_exceptions=True)


async def _await_exit(
    proc: asyncio.subprocess.Process,
    completion: asyncio.Task[tuple[int, bytes, bool, bytes, bool]],
    timeout: float,
) -> bool:
    """Wait for the command itself to exit; False if ``timeout`` passes first.

    Pipe EOF is not that signal. A background child that inherited the pipes
    keeps them open after the command has exited, and waiting for EOF turned
    ``sh -c 'daemon & exit 0'`` into a timeout (#4529). ``returncode`` is set
    when the process exits, independent of its pipes.
    """

    deadline = time.monotonic() + max(timeout, 0.0)
    while not completion.done() and proc.returncode is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        await asyncio.wait(
            {completion},
            timeout=min(_EXIT_POLL_SECONDS, remaining),
        )
    return True


async def run_bounded_subprocess(
    cmd: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float,
    max_output_bytes: int = DEFAULT_CAPTURE_LIMIT_BYTES,
    terminate_grace: float = DEFAULT_TERMINATE_GRACE_SECONDS,
    reap_timeout: float = DEFAULT_REAP_TIMEOUT_SECONDS,
) -> BoundedProcessResult:
    """Run an argv command with bounded output and process-tree cleanup.

    Launch errors retain their original exception types for caller-side error
    classification. Timeout is represented by ``timed_out``. Every exit path
    (success, timeout, error, cancellation) first drives the private process
    group to a bounded terminal cleanup outcome, so detached descendants that
    closed or redirected the inherited pipes cannot outlive this call.

    Only the command's own exit ends the wait (#4529). A descendant that still
    holds the inherited pipes after that gets ``_PIPE_GRACE_SECONDS`` to finish
    writing, and is then swept with the rest of the group: anything it would
    have written later is cut off, and nothing in the result flags it. The
    output of record is the command's own, not a background child's.
    """

    argv = tuple(str(part) for part in cmd)
    if not argv:
        raise ValueError("cmd must not be empty")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    if max_output_bytes < 0:
        raise ValueError("max_output_bytes must not be negative")
    if terminate_grace < 0:
        raise ValueError("terminate_grace must not be negative")
    if reap_timeout <= 0:
        raise ValueError("reap_timeout must be positive")

    started = time.monotonic()
    deadline = started + timeout
    launch = asyncio.create_task(
        start_async_process(
            argv,
            cwd=cwd,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        ),
        name="bounded-subprocess-launch",
    )
    try:
        launched, _pending = await asyncio.wait({launch}, timeout=timeout)
    except asyncio.CancelledError as cancellation:
        launch.cancel()
        outcome = await await_owned_task(launch, cancellation)
        raise_owned_outcome(outcome, operation="cancelled subprocess launch")
        raise AssertionError("cancelled launch unexpectedly returned")
    if not launched:
        # ``start_async_process`` owns the cancellation gap: cancelling it
        # waits for an in-flight OS launch, then terminates/reaps any process
        # that appeared. Only after that terminal acknowledgement may this
        # bounded operation report its launch timeout.
        launch.cancel()
        outcome = await await_owned_task(launch)
        if outcome.error is not None and not isinstance(
            outcome.error, asyncio.CancelledError
        ):
            raise outcome.error
        return BoundedProcessResult(
            argv=argv,
            returncode=-1,
            stdout=b"",
            stderr=b"",
            duration_ms=int((time.monotonic() - started) * 1000),
            timed_out=True,
        )
    proc = launch.result()
    completion = asyncio.create_task(
        _collect_process(proc, max_output_bytes),
        name=f"subprocess-{proc.pid}-completion",
    )
    remaining = max(deadline - time.monotonic(), 0.0)
    try:
        exited = await _await_exit(proc, completion, remaining)
        if exited and not completion.done():
            # The command exited but something still holds its pipes. Give
            # output already in flight a moment to land; the cleanup below
            # then sweeps the holder with the rest of the group, cutting off
            # whatever it would have written after the grace.
            await asyncio.wait({completion}, timeout=_PIPE_GRACE_SECONDS)
    except asyncio.CancelledError as cancellation:
        cleanup = asyncio.create_task(
            _terminate_and_await(
                proc,
                completion,
                terminate_grace=terminate_grace,
                reap_timeout=reap_timeout,
            ),
            name=f"subprocess-{proc.pid}-cancellation-cleanup",
        )
        outcome = await await_owned_task(cleanup, cancellation)
        raise_owned_outcome(outcome, operation="cancelled subprocess cleanup")
        raise AssertionError("cancelled cleanup unexpectedly returned")

    # Both branches settle through the same tree cleanup: on timeout it kills
    # the still-running command, and on normal completion it sweeps any
    # detached descendant that survived the root exit (a child that kept,
    # closed or redirected the inherited pipes would otherwise outlive this
    # call). Only the command's own exit decides ``timed_out``.
    timed_out = not exited
    phase = "timed-out" if timed_out else "completed"
    cleanup = asyncio.create_task(
        _terminate_and_await(
            proc,
            completion,
            terminate_grace=terminate_grace,
            reap_timeout=reap_timeout,
        ),
        name=f"subprocess-{proc.pid}-{phase}-cleanup",
    )
    outcome = await await_owned_task(cleanup)
    captured = raise_owned_outcome(
        outcome,
        operation=f"{phase} subprocess cleanup",
    )

    returncode, stdout, stdout_truncated, stderr, stderr_truncated = captured
    return BoundedProcessResult(
        argv=argv,
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        duration_ms=int((time.monotonic() - started) * 1000),
        timed_out=timed_out,
        stdout_truncated=stdout_truncated,
        stderr_truncated=stderr_truncated,
    )


__all__ = [
    "BoundedProcessResult",
    "DEFAULT_CAPTURE_LIMIT_BYTES",
    "run_bounded_subprocess",
]
