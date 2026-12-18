"""Exited members of a private process group are reaped, not counted (#4514).

When Kestrel runs as PID 1 with no init (``exec uvicorn`` in the Cloud Run and
multi-agent images), a grandchild orphaned by its subprocess parent is
re-parented to Kestrel. Nothing reaped it, so its zombie kept
``killpg(pgid, 0)`` succeeding and detached cleanup raised
``SubprocessCleanupError`` every time.

These tests build that state with real processes: members spawned straight
into a group as children of the test process stand in for adopted orphans.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from kestrel_sovereign import _async_process

REPO_ROOT = Path(__file__).resolve().parents[2]

# ``os.waitid`` observes an exited child without reaping it. It is missing on
# Windows and, before Python 3.13, on macOS.
pytestmark = pytest.mark.skipif(
    not hasattr(os, "waitid"), reason="needs POSIX process groups and os.waitid"
)


@pytest.fixture
def spawned():
    """Spawn children into a chosen process group; reap any the test leaves."""

    pids: list[int] = []

    def spawn(argv: list[str], process_group: int) -> int:
        pid = os.posix_spawnp(argv[0], argv, os.environ, setpgroup=process_group)
        pids.append(pid)
        return pid

    yield spawn
    for pid in pids:
        if _unreaped(pid):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, 0)


def _wait_until_exited(pid: int) -> None:
    """Block until ``pid`` exits, leaving it an unreaped zombie."""

    os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)


def _unreaped(pid: int) -> bool:
    """Whether ``pid`` is still a child of this process that nobody reaped."""

    try:
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return False
    return True


def test_group_left_with_only_exited_children_is_dead_and_reaped(spawned):
    leader = spawned(["sleep", "30"], 0)
    members = [spawned(["true"], leader) for _ in range(2)]
    for member in members:
        _wait_until_exited(member)
    os.kill(leader, signal.SIGKILL)
    os.waitpid(leader, 0)  # what asyncio does for the root

    proc = SimpleNamespace(pid=leader, returncode=-signal.SIGKILL)

    assert _async_process._process_tree_alive(proc) is False
    assert not any(_unreaped(member) for member in members)


def test_unreaped_root_is_left_for_asyncio(spawned):
    """The root's exit status belongs to asyncio: never reap it first."""

    root = spawned(["true"], 0)
    _wait_until_exited(root)

    proc = SimpleNamespace(pid=root, returncode=None)

    assert _async_process._process_tree_alive(proc) is True
    assert _unreaped(root)


def test_live_member_keeps_group_alive(spawned):
    leader = spawned(["sleep", "30"], 0)
    member = spawned(["sleep", "30"], leader)
    os.kill(leader, signal.SIGKILL)
    os.waitpid(leader, 0)

    proc = SimpleNamespace(pid=leader, returncode=-signal.SIGKILL)

    assert _async_process._process_tree_alive(proc) is True
    assert _unreaped(member)


_ORPHAN_REAPER_PROGRAM = textwrap.dedent(
    """
    import asyncio
    import ctypes
    import os
    import sys
    import time

    from kestrel_sovereign._async_process import (
        start_async_process,
        terminate_process_tree,
    )

    PR_SET_CHILD_SUBREAPER = 36
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        sys.exit(f"prctl failed: errno {ctypes.get_errno()}")

    def parent_of(pid):
        with open(f"/proc/{pid}/stat", "rb") as stat_file:
            return int(stat_file.read().rpartition(b")")[2].split()[1])

    async def main():
        # The child forks a grandchild and exits. Like PID 1, this process
        # adopts the orphan, and like uvicorn it never waits on it.
        proc = await start_async_process(
            ["/bin/sh", "-c", "sleep 30 & echo $!"],
            stdout=asyncio.subprocess.PIPE,
        )
        orphan = int(await proc.stdout.readline())
        deadline = time.monotonic() + 10
        while parent_of(orphan) != os.getpid():
            if time.monotonic() > deadline:
                sys.exit(f"orphan {orphan} was never adopted")
            await asyncio.sleep(0.05)

        await terminate_process_tree(proc, terminate_grace=0.2, reap_timeout=0.5)

        try:
            os.waitpid(orphan, os.WNOHANG)
        except ChildProcessError:
            return
        sys.exit(f"adopted orphan {orphan} was left unreaped")

    asyncio.run(main())
    print("cleanup-ok")
    """
)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="needs PR_SET_CHILD_SUBREAPER"
)
def test_orphaned_grandchild_does_not_fail_cleanup_under_reaper():
    """The issue's scenario: Kestrel adopts an orphan it never waits on."""

    result = subprocess.run(
        [sys.executable, "-c", _ORPHAN_REAPER_PROGRAM],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr[-2000:]
    assert "cleanup-ok" in result.stdout
