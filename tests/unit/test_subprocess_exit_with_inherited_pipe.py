"""A command that exits is not timed out because a child kept its pipes (#4529).

``sh -c 'sleep 30 & exit 0'`` exits 0 at once, but the background ``sleep``
inherits stdout and stderr. Both runners waited for pipe EOF, so the command
was reported ``timed_out`` after the full timeout.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from kestrel_sovereign.features.computer_use.backends.local import LocalSandboxBackend

REPO_ROOT = Path(__file__).resolve().parents[2]
GRANTS = frozenset({"shell_execution_sandboxed", "shell_execution_host"})

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs /bin/sh")


@pytest.mark.asyncio
async def test_local_backend_uncaptured_exit_is_not_a_timeout():
    backend = LocalSandboxBackend(GRANTS)

    began = time.monotonic()
    result = await backend.exec(
        ["sh", "-c", "echo started; sleep 30 & echo $!; exit 0"],
        cwd=None,
        env=None,
        timeout=10,
    )
    elapsed = time.monotonic() - began

    lines = result.stdout.split()
    background_pid = int(lines[-1]) if len(lines) == 2 else None
    try:
        assert result.returncode == 0
        assert result.timed_out is False
        assert lines[0] == "started"
        assert elapsed < 5, f"waited {elapsed:.1f}s on a pipe held by a child"
        # Not waiting for the child is only honest if the result says so.
        assert result.writers_remaining is True
    finally:
        if background_pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(background_pid, signal.SIGKILL)


@pytest.mark.asyncio
async def test_local_backend_uncaptured_late_writer_is_not_reported_final():
    """A child that writes after the drain grace is cut off, and says so.

    The readers stop at the grace once the command has exited, so ``late``
    is never read. Before the flag was carried over, the run came back with
    ``stdout='early\\n'``, nothing truncated, ``writers_remaining=False``:
    a false ``complete`` from ``shell``.
    """
    backend = LocalSandboxBackend(GRANTS)

    result = await backend.exec(
        ["sh", "-c", "echo early; (sleep 3; echo late) & echo $!; exit 0"],
        cwd=None,
        env=None,
        timeout=10,
    )

    lines = result.stdout.split()
    background_pid = int(lines[-1]) if len(lines) == 2 else None
    try:
        assert result.returncode == 0
        assert result.timed_out is False
        assert lines[0] == "early"
        assert "late" not in result.stdout
        assert result.truncated_stdout is False
        assert result.writers_remaining is True
    finally:
        if background_pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(background_pid, signal.SIGKILL)


@pytest.mark.asyncio
async def test_local_backend_uncaptured_plain_command_leaves_no_writers():
    """Control: the flag must mean something, or every run is PARTIAL."""
    backend = LocalSandboxBackend(GRANTS)

    result = await backend.exec(
        ["sh", "-c", "echo done"],
        cwd=None,
        env=None,
        timeout=10,
    )

    assert result.stdout == "done\n"
    assert result.writers_remaining is False


@pytest.mark.asyncio
async def test_local_backend_uncaptured_timeout_is_still_a_timeout():
    backend = LocalSandboxBackend(GRANTS)

    result = await backend.exec(
        ["sh", "-c", "echo started; exec sleep 30"],
        cwd=None,
        env=None,
        timeout=0.5,
    )

    assert result.timed_out is True
    assert result.stdout.strip() == "started"


# The bounded runner sweeps the background child with the rest of the group.
# On Linux the scenario process marks itself a child subreaper, so the orphaned
# ``sleep`` is re-parented to it and can be reaped there; some containers and
# CI sandboxes run without an init that would reap it (see #4514).
_BOUNDED_PROGRAM = textwrap.dedent(
    """
    import asyncio
    import ctypes
    import sys
    import time

    from kestrel_sovereign._bounded_subprocess import run_bounded_subprocess

    if sys.platform.startswith("linux"):
        PR_SET_CHILD_SUBREAPER = 36
        ctypes.CDLL(None, use_errno=True).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)

    async def main():
        began = time.monotonic()
        result = await run_bounded_subprocess(
            ["/bin/sh", "-c", "echo started; sleep 30 & exit 0"],
            timeout=10,
        )
        elapsed = time.monotonic() - began
        assert result.returncode == 0, result
        assert result.timed_out is False, result
        assert result.stdout == b"started\\n", result
        assert elapsed < 5, f"waited {elapsed:.1f}s on a pipe held by a child"

        result = await run_bounded_subprocess(
            ["/bin/sh", "-c", "echo started; exec sleep 30"],
            timeout=0.5,
        )
        assert result.timed_out is True, result
        assert result.stdout == b"started\\n", result

    asyncio.run(main())
    print("bounded-ok")
    """
)


def test_bounded_subprocess_exit_is_not_a_timeout():
    result = subprocess.run(
        [sys.executable, "-c", _BOUNDED_PROGRAM],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, (result.stdout + result.stderr)[-2000:]
    assert "bounded-ok" in result.stdout
