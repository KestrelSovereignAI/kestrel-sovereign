"""A process group left holding only zombies is dead, not alive (#4514).

When Kestrel runs as PID 1 with no init (``exec uvicorn`` in the Cloud Run and
multi-agent images), orphaned grandchildren are re-parented to Kestrel and
nothing reaps them. ``killpg(pgid, 0)`` keeps succeeding on those zombies, so
detached cleanup used to raise ``SubprocessCleanupError`` every time.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from kestrel_sovereign import _async_process


REPO_ROOT = Path(__file__).resolve().parents[2]
GROUP = 4242


def _write_stat(proc_root: Path, pid: int, comm: str, state: str, pgrp: int) -> None:
    (proc_root / str(pid)).mkdir()
    (proc_root / str(pid) / "stat").write_text(
        f"{pid} ({comm}) {state} 1 {pgrp} {pgrp} 0 -1 4194560 0 0 0 0\n"
    )


@pytest.fixture
def fake_group(monkeypatch, tmp_path):
    """A POSIX group that ``killpg`` reports as existing, with a fake ``/proc``."""

    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    (proc_root / "self").mkdir()  # non-numeric entries are skipped
    monkeypatch.setattr(_async_process, "_PROC_ROOT", str(proc_root))
    monkeypatch.setattr(_async_process, "is_windows", lambda: False)
    monkeypatch.setattr(_async_process.os, "killpg", lambda pgid, sig: None)
    return proc_root, SimpleNamespace(pid=GROUP, returncode=0)


def test_group_of_only_zombies_is_not_alive(fake_group):
    proc_root, proc = fake_group
    _write_stat(proc_root, GROUP + 1, "sleep", "Z", GROUP)
    _write_stat(proc_root, GROUP + 2, "weird ) name (", "Z", GROUP)
    _write_stat(proc_root, 7, "uvicorn", "S", 7)

    assert _async_process._process_tree_alive(proc) is False


def test_group_with_one_running_member_is_alive(fake_group):
    proc_root, proc = fake_group
    _write_stat(proc_root, GROUP + 1, "sleep", "Z", GROUP)
    _write_stat(proc_root, GROUP + 2, "worker", "S", GROUP)

    assert _async_process._process_tree_alive(proc) is True


def test_group_with_no_visible_member_keeps_killpg_answer(fake_group):
    """Hidden ``/proc`` entries must not turn an unseen live member into dead."""

    proc_root, proc = fake_group
    _write_stat(proc_root, 7, "uvicorn", "S", 7)

    assert _async_process._process_tree_alive(proc) is True


def test_unreadable_proc_keeps_killpg_answer(fake_group, monkeypatch, tmp_path):
    _, proc = fake_group
    monkeypatch.setattr(_async_process, "_PROC_ROOT", str(tmp_path / "missing"))

    assert _async_process._process_tree_alive(proc) is True


_ORPHAN_REAPER_PROGRAM = textwrap.dedent(
    """
    import asyncio
    import ctypes
    import os
    import sys

    from kestrel_sovereign._async_process import (
        start_async_process,
        terminate_process_tree,
    )

    PR_SET_CHILD_SUBREAPER = 36
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        sys.exit(f"prctl failed: errno {ctypes.get_errno()}")

    async def main():
        # The child forks a grandchild and exits. Like PID 1, this process
        # inherits the orphan and, like uvicorn, never reaps it.
        proc = await start_async_process(
            ["/bin/sh", "-c", "sleep 30 & exit 0"],
        )
        await asyncio.sleep(0.3)
        await terminate_process_tree(proc, terminate_grace=0.2, reap_timeout=0.5)

    asyncio.run(main())
    print("cleanup-ok")
    """
)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc and prctl")
def test_orphaned_grandchild_zombie_does_not_fail_cleanup_under_reaper():
    """The issue's scenario: Kestrel adopts an orphan it never reaps."""

    result = subprocess.run(
        [sys.executable, "-c", _ORPHAN_REAPER_PROGRAM],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr[-2000:]
    assert "cleanup-ok" in result.stdout
