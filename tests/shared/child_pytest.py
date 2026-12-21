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

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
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


#: Signals whose default action ends this process without unwinding it, and
#: which reach it as a member of a process group the child is no longer in:
#: coreutils ``timeout`` sends SIGTERM to its whole group, and a closed
#: terminal sends SIGHUP.
PARENT_SIGNALS = tuple(
    number for number in (signal.SIGTERM, getattr(signal, "SIGHUP", None)) if number is not None
)


class ChildGroupSurvived(AssertionError):
    """A process of the child's group was still alive after SIGKILL.

    ``output`` is what the child wrote before its group was ended.
    """

    output = ""


class ParentSignalled(InterruptedError):
    """This process received SIGTERM or SIGHUP while the child ran.

    The child's group has been ended, and the handler this process had for
    the signal ran after that and returned. ``signal`` is the signal's number.
    """

    def __init__(self, number: int) -> None:
        super().__init__(
            f"{signal.Signals(number).name} arrived while the child ran: its group "
            "was ended, and this process's own handler for it then returned"
        )
        self.signal = number


@contextmanager
def _parent_signals_deferred() -> Iterator[list[int]]:
    """Hold back SIGTERM and SIGHUP until the block has ended the child's group.

    While the block runs, a signal in ``PARENT_SIGNALS`` is recorded, in the
    yielded list, instead of acting on arrival. When the block exits, however
    it exits, the previous handlers are restored and the first recorded
    signal is raised again, so it does whatever it would have done (by
    default, end this process), only after the cleanup rather than instead of
    it. If its handler returns instead, ``ParentSignalled`` is raised: the
    child was ended early, and no result of it is reported as its own.

    A previous Python handler is deferred too, not left to run: one can end
    this process without unwinding it, as ``resource_registry``'s does by
    sending the signal again under the default handler.

    The handler here records and does not raise: an exception raised from it
    could land anywhere in the block, the cleanup included, and abort the
    cleanup before its ``killpg``. The wait polls the list instead.

    Not covered: a signal that is ignored (it ends nothing, so the child is
    ended as usual), one whose handler was installed outside Python
    (``signal.getsignal`` returns ``None`` and it cannot be put back), and
    any call off the main thread, where handlers cannot be set. In the last
    two, either signal can end this process and leave the child's group
    running.
    """
    recorded: list[int] = []
    if threading.current_thread() is not threading.main_thread():
        yield recorded
        return
    previous = {}
    for number in PARENT_SIGNALS:
        handler = signal.getsignal(number)
        if handler is not None and handler is not signal.SIG_IGN:
            previous[number] = handler

    def record(number: int, _frame: object) -> None:
        recorded.append(number)

    try:
        for number in previous:
            signal.signal(number, record)
        yield recorded
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
        if recorded:
            signal.raise_signal(recorded[0])  # runs a Python handler before returning
            raise ParentSignalled(recorded[0])


def _has_exited(child: subprocess.Popen) -> bool:
    """Whether ``child`` has exited; it stays a zombie if so.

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
        return child.poll() is not None
    flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
    return os.waitid(os.P_PID, child.pid, flags) is not None


def _wait_without_reaping(
    child: subprocess.Popen, timeout: float, signalled: list[int],
) -> bool:
    """Whether ``child`` exited within ``timeout`` and before a deferred signal.

    It returns ``False`` as soon as ``signalled`` is not empty, so a signal
    held back by ``_parent_signals_deferred`` ends the wait early.
    """
    deadline = time.monotonic() + timeout
    while True:
        if _has_exited(child):
            return True
        if signalled or time.monotonic() >= deadline:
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


def _read_output(stream) -> str:
    stream.seek(0)
    return stream.read().decode("utf-8", errors="replace")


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

    The cleanup runs in this process. Because the child is in its own
    session, nothing else ends it with its parent, and a signal sent to the
    parent's process group no longer reaches it. SIGINT raises
    ``KeyboardInterrupt``, which unwinds through the cleanup. SIGTERM and
    SIGHUP can end this process without unwinding, so while the child runs
    they are held back until its group is gone and then raised again; if this
    process outlives one, the call raises ``ParentSignalled``
    (``_parent_signals_deferred``). That needs the main thread: called from
    any other, either signal ends this process and leaves the child's group
    running. So does any exit without unwinding: SIGKILL, or pytest-timeout's
    ``thread`` method, which calls ``os._exit``.

    stdout and stderr are one stream, in ``stdout`` (``stderr`` is ``""``).
    They go to a file, not a pipe: a pipe is held open by every descendant,
    so reading it to its end waits for exactly the processes this must not
    wait for. ``TimeoutExpired.output`` and ``ChildGroupSurvived.output``
    carry what was written.
    """
    if os.name != "posix":  # no sessions or process groups to signal
        completed = subprocess.run(
            command, cwd=cwd, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=timeout,
        )
        completed.stderr = ""
        return completed
    with _parent_signals_deferred() as signalled, tempfile.TemporaryFile() as stream:
        child = subprocess.Popen(
            command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            exited = _wait_without_reaping(child, timeout, signalled)
        finally:
            try:
                _end_group(child)
            except ChildGroupSurvived as survived:
                survived.output = _read_output(stream)
                survived.add_note(f"output of the child:\n{survived.output}")
                raise
        output = _read_output(stream)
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
