"""Shared subprocess helpers for the host-side bash-to-Python ports
(epic #1050).

The verify-install / demo-runner / docker-remote / agent-docker CLI
modules all spawn long-running subprocesses (uvicorn, docker run,
playwright test) and need the same three primitives:

- :func:`run_streaming` — ``subprocess.run`` with streamed stdout/stderr
  (no ``capture_output=True``; codex's Tier 1.3 lesson — buffered output
  makes long-running installs/builds look hung).
- :func:`start_background_process` — ``subprocess.Popen`` with
  ``start_new_session=True`` on POSIX and ``CREATE_NEW_PROCESS_GROUP``
  on Windows so SIGTERM/Ctrl+Break reaches worker children.
- :func:`stop_process` — best-effort termination that walks the process
  tree (``os.killpg`` on POSIX, ``taskkill /F /T`` on Windows), escalating
  to ``SIGKILL`` for the whole group and waiting for it to empty. Cleanup,
  not assertion — failures swallowed.
- :func:`wait_for_health` — poll ``http://127.0.0.1:<port>/health``
  until 200 or timeout. Same idiom as
  :class:`kestrel_sovereign.multi_agent.process_manager.ProcessManager`.

``cli_verify_install.py`` predates this module and keeps its own
in-module copies of the streaming and health helpers (the extraction is
risky for that file's identity-bootstrap path); its launch and stop go
through this module so process-group cleanup has one implementation.
New modules in tier 3 use this shared surface so the same idiom isn't
copy-pasted three more times.

Async process ownership lives in :mod:`kestrel_sovereign._async_process`, and
bounded captured execution lives in
:mod:`kestrel_sovereign._bounded_subprocess`. Both launch paths reuse
:func:`new_process_group_kwargs` so sync and async group setup cannot drift.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import weakref
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


# Bound on waiting for a process group to empty after ``SIGKILL``.
_KILL_REAP_SECONDS = 5.0
_GROUP_POLL_SECONDS = 0.05

# Processes :func:`start_background_process` launched as leaders of their own
# process group. For these, :func:`stop_process` signals the group by the
# leader's PID even after the leader has been reaped, because the workers it
# left are what remains to stop (#4520). POSIX does not reuse a PID while a
# process group with that ID still has members, so while any member is left,
# a group that answers to that ID is this one.
#
# That stops holding once the group has emptied. The PID is then free, and a
# new process that takes it and leads a group of its own would be signalled
# (and its members reaped from) as if it were this group. Nothing here can
# tell the two apart, so the window is accepted rather than guarded: it needs
# an exact PID reuse between the last member exiting and the call, and the
# callers (``cli_demo``, ``cli_verify_install``) stop their processes as soon
# as they are done with them.
_PRIVATE_GROUP_LEADERS: "weakref.WeakSet[subprocess.Popen[bytes]]" = (
    weakref.WeakSet()
)


def is_windows() -> bool:
    """Single source of truth for the platform branch in this module."""
    return sys.platform == "win32"


def new_process_group_kwargs() -> dict[str, Any]:
    """Keyword arguments that give sync or async subprocesses a private group."""

    if is_windows():
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}


def run_streaming(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    check: bool = False,
) -> int:
    """Run ``cmd`` with stdout/stderr streamed live to the parent
    console; return the exit code.

    Codex's Tier 1.3 review caught that ``capture_output=True``
    buffers everything until exit — for ``docker build``,
    ``npx playwright test``, or ``uvicorn`` boot the operator wants
    to see progress. We deliberately do *not* pass ``capture_output``.
    """
    completed = subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        env=dict(env) if env is not None else None,
        check=check,
    )
    return completed.returncode


def start_background_process(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    stdout: Optional[int] = None,
    stderr: Optional[int] = None,
) -> "subprocess.Popen[bytes]":
    """Spawn ``cmd`` as a background process in a new session/process
    group, so :func:`stop_process` can later signal the whole tree.

    On POSIX we ``start_new_session=True`` (calls ``setsid()``); on
    Windows we use ``CREATE_NEW_PROCESS_GROUP`` so we can later send
    ``CTRL_BREAK_EVENT`` if needed. Same idiom as
    :class:`kestrel_sovereign.multi_agent.process_manager.ProcessManager`.

    ``stdout`` / ``stderr`` accept the usual ``subprocess`` sentinels
    (None = inherit, ``subprocess.DEVNULL``, an open file descriptor).
    Pass an open file FD if you want logs to a file rather than the
    parent terminal — e.g. uvicorn-as-demo-server.
    """
    kwargs: dict = {
        "cwd": str(cwd) if cwd else None,
        "env": dict(env) if env is not None else None,
        "stdout": stdout,
        "stderr": stderr,
    }
    kwargs.update(new_process_group_kwargs())
    proc = subprocess.Popen(list(cmd), **kwargs)  # type: ignore[arg-type]
    if not is_windows():
        # A stand-in without weak-reference support is not remembered;
        # ``stop_process`` then identifies its group with ``getpgid``.
        with contextlib.suppress(TypeError):
            _PRIVATE_GROUP_LEADERS.add(proc)
    return proc


def _private_group_id(proc: "subprocess.Popen[bytes]") -> Optional[int]:
    """The process group ``proc`` leads, or None if it leads none we know of.

    Must run before anything reaps an unremembered ``proc``: once its PID is
    released, a group with that ID may belong to an unrelated process.
    """

    if proc in _PRIVATE_GROUP_LEADERS:
        return proc.pid
    if proc.returncode is not None:
        return None
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        return None
    # A child that shares our group must never be signalled by group: that
    # would signal the caller too.
    return pgid if pgid == proc.pid else None


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _signal_group(
    proc: "subprocess.Popen[bytes]",
    pgid: int,
    sig: signal.Signals,
) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass
    except OSError:
        if proc.returncode is None:
            with contextlib.suppress(OSError):
                proc.send_signal(sig)


def _reap_exited_group_members(
    proc: "subprocess.Popen[bytes]",
    pgid: int,
) -> None:
    """Reap group members that exited as our children (see #4514).

    Orphaned members are re-parented to PID 1 or the nearest subreaper. When
    that is this process, nobody else will wait on them and their zombies keep
    the group visible to ``killpg(pgid, 0)``. Only after the leader has been
    reaped through ``proc``, so its exit status still lands on ``proc``.
    """

    if proc.returncode is None:
        return
    while True:
        try:
            reaped_pid, _ = os.waitpid(-pgid, os.WNOHANG)
        except ChildProcessError:
            return
        if reaped_pid == 0:
            return


def _wait_for_group_exit(
    proc: "subprocess.Popen[bytes]",
    pgid: int,
    timeout: float,
) -> bool:
    """Wait until the leader is reaped and the group has no members left."""

    deadline = time.monotonic() + max(timeout, 0.0)
    while True:
        proc.poll()
        _reap_exited_group_members(proc, pgid)
        if proc.returncode is not None and not _group_alive(pgid):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_GROUP_POLL_SECONDS)


def _stop_leader_only(
    proc: "subprocess.Popen[bytes]",
    timeout: float,
) -> None:
    if proc.poll() is not None:
        return
    with contextlib.suppress(OSError):
        proc.terminate()
    try:
        proc.wait(timeout=timeout)
        return
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(OSError):
        proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=_KILL_REAP_SECONDS)


def stop_process(
    proc: "subprocess.Popen[bytes]",
    *,
    timeout: float = 10.0,
) -> None:
    """Terminate ``proc`` and its children best-effort; cleanup, not
    assertion — every OSError is swallowed.

    On POSIX, when ``proc`` leads its own process group (as
    :func:`start_background_process` arranges), the whole group gets
    ``SIGTERM``, then ``SIGKILL`` after ``timeout`` seconds, and the call
    waits a bounded time for the group to empty. That holds even when the
    leader has already exited: its workers are what is left to stop
    (#4520). A process that shares a group with others is signalled alone.

    On Windows we use ``taskkill /F /T`` to walk the process tree, which
    needs the root alive (see #4129).
    """
    if is_windows():
        if proc.poll() is not None:
            return
        with contextlib.suppress(OSError):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                check=False,
            )
        _stop_leader_only(proc, timeout)
        return

    pgid = _private_group_id(proc)
    if pgid is None:
        _stop_leader_only(proc, timeout)
        return

    proc.poll()
    _reap_exited_group_members(proc, pgid)
    if proc.returncode is not None and not _group_alive(pgid):
        return
    _signal_group(proc, pgid, signal.SIGTERM)
    if _wait_for_group_exit(proc, pgid, timeout):
        return
    _signal_group(proc, pgid, signal.SIGKILL)
    _wait_for_group_exit(proc, pgid, _KILL_REAP_SECONDS)


def wait_for_health(
    port: int,
    *,
    host: str = "127.0.0.1",
    timeout: float = 60.0,
    poll_interval: float = 1.0,
    proc: Optional["subprocess.Popen[bytes]"] = None,
) -> bool:
    """Poll ``http://<host>:<port>/health`` until it returns 200 or
    the deadline elapses. Returns True on health, False on timeout
    OR on subprocess exit (when ``proc`` is supplied and dies before
    becoming healthy).

    The bash predecessors ``sleep``ed unconditionally; we poll because
    cold uvicorn boot can be slower under heavy load and a fixed sleep
    is racy. ``proc`` lets the caller fail-fast: if uvicorn died the
    log is more useful than another 50 seconds of polling.
    """
    url = f"http://{host}:{port}/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, urllib.error.HTTPError, OSError):
            pass
        time.sleep(poll_interval)
    return False


__all__ = [
    "is_windows",
    "new_process_group_kwargs",
    "run_streaming",
    "start_background_process",
    "stop_process",
    "wait_for_health",
]
