"""Run a child pytest that takes nothing from the session that starts it (#3669).

A test of a pytest plugin runs the plugin in a child pytest. The child is
started from inside the parent's test, so it inherits the parent's environment:
``PYTEST_ADDOPTS`` and ``PYTEST_PLUGINS`` change what it loads and runs, and
under xdist ``PYTEST_XDIST_WORKER`` and its siblings describe the parent's
worker, not the child. Its configuration comes from its own ``pytest.ini`` and
command line only, so the parent's ``pyproject.toml`` options, its ``-n`` and
its timeouts never reach it.

The child also leaves nothing behind (#4358). ``subprocess.run(timeout=...)``
kills the process it started and no other, and a child pytest under xdist has
workers: on 2026-12-02 two of them, hung on purpose by a test whose backstop
had been mutated away, outlived their controller and spun a core each for
seven hours. ``run_in_own_group`` starts the child as the leader of its own
session and ends that whole process group on every exit path.
"""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: pytest's CI detection (``_pytest.compat.running_on_ci``) reads these. Either
#: one stops the child truncating its summary lines and assertion diffs, so
#: its output in CI would differ from the same run anywhere else.
CI_VARIABLES = ("CI", "BUILD_NUMBER")


def child_pytest_env() -> dict[str, str]:
    """This process's environment without pytest's own variables.

    Every ``PYTEST_`` variable is dropped and plugin autoload is off, so the
    child loads exactly the plugins its command line names with ``-p``. The
    CI markers are dropped too, so the child formats its output the same way
    wherever the parent runs. The import path is the package root only:
    forwarding ``sys.path`` lets a package directory shadow a stdlib module in
    the child.
    """
    env = {
        name: value for name, value in os.environ.items()
        if not name.startswith("PYTEST_") and name not in CI_VARIABLES
    }
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    return env


#: How long a SIGKILLed process group may take to disappear.
GROUP_REAP_SECONDS = 10.0

_POLL_SECONDS = 0.02


class ChildGroupSurvived(AssertionError):
    """A process of the child's group was still alive after SIGKILL."""


def _wait_without_reaping(child: subprocess.Popen, timeout: float) -> bool:
    """Whether ``child`` exited within ``timeout``; it stays a zombie if so.

    The unreaped leader keeps its pid, which is the group's id, so the id
    cannot be handed to an unrelated process before the group is signalled.

    That guarantee holds only where ``os.waitid`` exists. The fallback below
    reaps the leader, which frees its pid before ``_end_group`` calls
    ``killpg``. If no other member is left to hold the group id, the pid can
    in theory be reused in that window (pid wraparound), and the kill would
    then reach an unrelated process group with the same id.
    """
    if not hasattr(os, "waitid"):  # macOS before Python 3.13
        # Reaps the leader: the group id is not protected from reuse here.
        try:
            child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        return True
    deadline = time.monotonic() + timeout
    flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
    while True:
        if os.waitid(os.P_PID, child.pid, flags) is not None:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_POLL_SECONDS)


def _live_members(group: int) -> list[int]:
    """The pids in ``group`` that are running; ``[-1]`` when they cannot be listed."""
    try:
        os.killpg(group, 0)
    except (ProcessLookupError, PermissionError):
        # No such group, or (macOS) a group of zombies only.
        return []
    try:
        import psutil
    except ImportError:
        return [-1]
    alive = []
    for process in psutil.process_iter(["pid", "status"]):
        try:
            if (
                os.getpgid(process.info["pid"]) == group
                and process.info["status"] != psutil.STATUS_ZOMBIE
            ):
                alive.append(process.info["pid"])
        except (ProcessLookupError, PermissionError):
            continue
    return alive


def _end_group(child: subprocess.Popen) -> None:
    """SIGKILL every process of ``child``'s group, reap it, and see them gone.

    A killed worker is its dead controller's child, so it is reaped by init
    and not by this process; until then it is a zombie, which runs nothing
    and does not count as a survivor.
    """
    group = child.pid
    try:
        os.killpg(group, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass  # every member has already exited
    child.wait()
    deadline = time.monotonic() + GROUP_REAP_SECONDS
    while alive := _live_members(group):
        if time.monotonic() >= deadline:
            raise ChildGroupSurvived(
                f"process group {group} outlived SIGKILL by {GROUP_REAP_SECONDS}s: {alive}"
            )
        time.sleep(_POLL_SECONDS)


def run_in_own_group(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
) -> subprocess.CompletedProcess:
    """Run ``command`` and leave no process of it behind (#4358).

    The child leads a new session, so it and everything it starts (a pytest's
    xdist workers) are one process group, and that group is killed and seen
    gone however this returns: a normal exit, ``subprocess.TimeoutExpired``
    after ``timeout``, or any other exception. A descendant that starts its
    own session leaves the group and is not covered.

    The cleanup runs in this process, as it unwinds. Because the child is in
    its own session, nothing else ends it with its parent: a parent killed
    without unwinding (SIGKILL, or pytest-timeout's ``thread`` method, which
    calls ``os._exit``) leaves the child and its group running.

    stdout and stderr are one stream, in ``stdout`` (``stderr`` is ``""``).
    They go to a file, not a pipe: a pipe is held open by every descendant,
    so reading it to its end waits for exactly the processes this must not
    wait for. ``TimeoutExpired.output`` carries what was written.
    """
    if os.name != "posix":  # no sessions or process groups to signal
        completed = subprocess.run(
            command, cwd=cwd, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=timeout,
        )
        completed.stderr = ""
        return completed
    with tempfile.TemporaryFile() as stream:
        child = subprocess.Popen(
            command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            exited = _wait_without_reaping(child, timeout)
        finally:
            _end_group(child)
        stream.seek(0)
        output = stream.read().decode("utf-8", errors="replace")
    if not exited:
        raise subprocess.TimeoutExpired(command, timeout, output=output)
    return subprocess.CompletedProcess(command, child.returncode, output, "")


def run_child_pytest(
    directory: Path,
    *,
    conftest: str,
    test_file: str,
    source: str,
    args: list[str],
    timeout: float,
) -> subprocess.CompletedProcess:
    """Run ``test_file`` (written from ``source``) in ``directory``.

    The child's rootdir, ini file and cache are its own, and ``args`` name its
    plugins and options. Its stdout and stderr are one stream, as in a CI log.
    ``timeout`` bounds the child's liveness, not its duration. No process of
    the child, an xdist worker included, outlives this call
    (``run_in_own_group``).
    """
    ini = directory / "pytest.ini"
    ini.write_text("[pytest]\n", encoding="utf-8")
    (directory / "conftest.py").write_text(conftest, encoding="utf-8")
    (directory / test_file).write_text(source, encoding="utf-8")
    return run_in_own_group(
        [
            sys.executable, "-m", "pytest",
            "-c", str(ini), "--rootdir", str(directory), "-p", "no:cacheprovider",
            *args,
        ],
        cwd=directory,
        env=child_pytest_env(),
        timeout=timeout,
    )
