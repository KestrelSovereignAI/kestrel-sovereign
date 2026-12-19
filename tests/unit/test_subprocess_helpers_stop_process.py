"""``stop_process`` empties the whole process group, not just the leader (#4520).

Each scenario runs in its own Python process. On Linux that process marks
itself a child subreaper, so members orphaned by the leader's exit are
re-parented to it rather than to PID 1. That stands in for a real init, which
some containers (and CI sandboxes) lack, and for Kestrel running as PID 1,
where ``stop_process`` itself has to reap them.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from kestrel_sovereign import _subprocess_helpers

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX process groups"
)


_SCENARIO_PROGRAM = textwrap.dedent(
    """
    import ctypes
    import os
    import subprocess
    import sys
    import time
    from pathlib import Path

    from kestrel_sovereign._subprocess_helpers import (
        new_process_group_kwargs,
        start_background_process,
        stop_process,
    )

    mode, workdir = sys.argv[1], Path(sys.argv[2])

    if sys.platform.startswith("linux"):
        PR_SET_CHILD_SUBREAPER = 36
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)

    ignore_term = "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN)"
    child_code = (ignore_term if mode != "verify-install" else "pass") + (
        "; import time; time.sleep(60)"
    )
    leader_tail = (
        "sys.exit(0)"
        if mode in ("leader-exited", "verify-install")
        else ignore_term + "; time.sleep(60)"
    )
    leader_code = (
        "import subprocess, sys, time, pathlib\\n"
        f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}])\\n"
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid))\\n"
        f"{leader_tail}\\n"
    )

    pid_file = workdir / "child.pid"
    leader_argv = [sys.executable, "-c", leader_code, str(pid_file)]
    if mode == "unremembered":
        # Leads its own group, but was not launched by
        # ``start_background_process``: ``stop_process`` has to find the
        # group with ``getpgid`` while the leader is still alive.
        proc = subprocess.Popen(leader_argv, **new_process_group_kwargs())
    else:
        proc = start_background_process(leader_argv)
    deadline = time.monotonic() + 10
    while not pid_file.exists() or not pid_file.read_text():
        if time.monotonic() > deadline:
            sys.exit("child never started")
        time.sleep(0.02)
    child = int(pid_file.read_text())
    pgid = proc.pid

    if mode not in ("leader-alive", "unremembered"):
        # The caller already noticed the leader's exit and reaped it, as
        # ``wait_for_health(proc=...)`` does through ``proc.poll()``.
        proc.wait(timeout=10)

    began = time.monotonic()
    if mode == "verify-install":
        from kestrel_sovereign.cli_verify_install import _stop_process

        _stop_process(proc)
    else:
        stop_process(proc, timeout=0.3)
    elapsed = time.monotonic() - began

    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        pass
    else:
        os.killpg(pgid, 9)
        sys.exit(f"process group {pgid} survived stop_process (child {child})")
    print(f"group-gone {elapsed:.2f}")
    """
)


def _run_scenario(mode: str, tmp_path: Path) -> str:
    result = subprocess.run(
        [sys.executable, "-c", _SCENARIO_PROGRAM, mode, str(tmp_path)],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (result.stdout + result.stderr)[-2000:]
    return result.stdout


def test_group_is_stopped_after_its_leader_exited(tmp_path):
    """The issue's case: the leader is gone and a worker ignores SIGTERM."""

    out = _run_scenario("leader-exited", tmp_path)
    assert "group-gone" in out


def test_group_is_sigkilled_when_terminate_is_ignored(tmp_path):
    """Escalation reaches the workers, not just the leader."""

    out = _run_scenario("leader-alive", tmp_path)
    assert "group-gone" in out


def test_group_led_by_an_unremembered_process_is_stopped(tmp_path):
    """The ``getpgid(pid) == pid`` fallback: a group leader not launched by
    ``start_background_process`` still has its whole group stopped."""

    out = _run_scenario("unremembered", tmp_path)
    assert "group-gone" in out


def test_verify_install_stop_uses_the_group_cleanup(tmp_path):
    """``cli_verify_install`` no longer keeps its own copy with the early return."""

    out = _run_scenario("verify-install", tmp_path)
    assert "group-gone" in out


def test_process_in_callers_group_is_never_signalled_by_group(monkeypatch):
    """A child that shares our process group is stopped alone.

    Signalling its group would signal the caller too.
    """

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    group_signals: list[tuple[int, int]] = []
    monkeypatch.setattr(
        _subprocess_helpers.os,
        "killpg",
        lambda pgid, sig: group_signals.append((pgid, sig)),
    )
    try:
        _subprocess_helpers.stop_process(proc, timeout=5)
    finally:
        monkeypatch.undo()
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    assert (os.getpgrp(), signal.SIGTERM) not in group_signals
    assert proc.returncode == -signal.SIGTERM
