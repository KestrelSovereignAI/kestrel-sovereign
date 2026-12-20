"""A child pytest takes nothing from the session that starts it (#3669)."""

import os
import runpy
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from tests.shared import child_pytest
from tests.shared.child_pytest import (
    CI_VARIABLES,
    GROUP_REAP_SECONDS,
    PROJECT_ROOT,
    ChildGroupSurvived,
    child_pytest_env,
    run_child_pytest,
    run_in_own_group,
)

#: A liveness bound on the child, not a measurement: it runs one small test.
SUBPROCESS_TIMEOUT_SECONDS = 120


def test_the_child_inherits_no_pytest_variable_of_the_session(monkeypatch):
    """The child's plugins, options and xdist role are its command line's alone."""
    monkeypatch.setenv("PYTEST_ADDOPTS", "-n 4 --timeout=0")
    monkeypatch.setenv("PYTEST_PLUGINS", "pytest_cov")
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw3")
    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", "4")
    monkeypatch.setenv("PYTEST_TIMEOUT", "0")

    env = child_pytest_env()

    assert {name for name in env if name.startswith("PYTEST_")} == {
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
    }, sorted(env)
    assert env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"


@pytest.mark.timeout(SUBPROCESS_TIMEOUT_SECONDS + 15)
def test_the_child_does_not_run_as_ci(tmp_path, monkeypatch):
    """In CI pytest leaves summary lines untruncated, so every multi-line error
    appears twice in the child's output: once in full and once in the summary
    (#3671)."""
    for name in CI_VARIABLES:
        monkeypatch.setenv(name, "true")

    completed = run_child_pytest(
        tmp_path,
        conftest="",
        test_file="test_ci.py",
        source=(
            "from _pytest.compat import running_on_ci\n\n\n"
            "def test_not_on_ci():\n"
            "    assert not running_on_ci()\n"
        ),
        args=["test_ci.py"],
        timeout=SUBPROCESS_TIMEOUT_SECONDS,
    )

    assert completed.returncode == pytest.ExitCode.OK, completed.stdout


def test_the_child_imports_from_the_package_root_only(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")

    assert child_pytest_env()["PYTHONPATH"] == str(PROJECT_ROOT)


def test_child_runner_import_does_not_require_sighup(monkeypatch):
    monkeypatch.delattr(signal, "SIGHUP", raising=False)

    assert runpy.run_path(child_pytest.__file__)["PARENT_SIGNALS"] == (signal.SIGTERM,)


#: The child starts a grandchild that sleeps for an hour, records its pid and
#: then, with ``wait``, sleeps too. Both ignore SIGTERM, as a worker spinning
#: in C does: only the group's SIGKILL ends them.
SLEEPING_FAMILY = textwrap.dedent(
    """
    import signal
    import subprocess
    import sys
    import time

    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    grandchild = subprocess.Popen([
        sys.executable, "-c",
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(3600)",
    ])
    with open(sys.argv[1], "w", encoding="utf-8") as stream:
        stream.write(str(grandchild.pid))
    print("started", flush=True)
    if sys.argv[2] == "wait":
        time.sleep(3600)
    """
)

#: How long the grandchild may take to disappear once the helper has returned.
GONE_SECONDS = 10.0


def _is_running(pid: int) -> bool:
    """Whether ``pid`` is a process that can still run (a zombie cannot)."""
    import psutil

    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _assert_gone(pid: int) -> None:
    """``pid`` stops running within ``GONE_SECONDS``.

    The pid is never signalled here: if it survives, the session-long sleep
    ends it, and a recycled pid must not be touched by a test.
    """
    deadline = time.monotonic() + GONE_SECONDS
    while _is_running(pid):
        assert time.monotonic() < deadline, f"grandchild {pid} outlived its test"
        time.sleep(0.05)


def _sleeping_family(tmp_path, mode: str) -> tuple[list[str], "os.PathLike[str]"]:
    script = tmp_path / "family.py"
    script.write_text(SLEEPING_FAMILY, encoding="utf-8")
    pid_file = tmp_path / "grandchild.pid"
    return [sys.executable, str(script), str(pid_file), mode], pid_file


#: The timeout the family runs into. It must fire after the family has
#: started, so it bounds the family's start and is not a measurement of it.
FAMILY_TIMEOUT_SECONDS = 30


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")
@pytest.mark.timeout(FAMILY_TIMEOUT_SECONDS + 60)
def test_a_timeout_leaves_no_grandchild_of_the_child_running(tmp_path):
    """The xdist worker of #4358: its controller is killed, and so is it."""
    command, pid_file = _sleeping_family(tmp_path, "wait")

    with pytest.raises(subprocess.TimeoutExpired) as expired:
        run_in_own_group(
            command, cwd=tmp_path, env=child_pytest_env(), timeout=FAMILY_TIMEOUT_SECONDS,
        )

    assert expired.value.output == "started\n"
    _assert_gone(int(pid_file.read_text(encoding="utf-8")))


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")
@pytest.mark.timeout(60)
def test_a_child_that_exits_leaves_no_grandchild_running(tmp_path):
    """A controller that ends on its own can leave a hung worker just the same."""
    command, pid_file = _sleeping_family(tmp_path, "exit")

    completed = run_in_own_group(command, cwd=tmp_path, env=child_pytest_env(), timeout=30)

    assert (completed.returncode, completed.stdout, completed.stderr) == (0, "started\n", "")
    _assert_gone(int(pid_file.read_text(encoding="utf-8")))


#: A process that runs ``run_in_own_group`` on the sleeping family, loading
#: the helper by its path so that nothing of ``tests.shared`` (whose
#: resource registry can install its own SIGTERM handler) is imported.
#: ``resend`` gives it that registry's handler; ``returns`` a handler that
#: lets it keep running.
PARENT = textwrap.dedent(
    """
    import importlib.util
    import os
    from pathlib import Path
    import signal
    import sys

    spec = importlib.util.spec_from_file_location("child_pytest", sys.argv[1])
    child_pytest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(child_pytest)

    def resend(number, _frame):
        signal.signal(number, signal.SIG_DFL)
        os.kill(os.getpid(), number)

    def returns(number, _frame):
        print("handled", number, flush=True)

    if sys.argv[2] != "default":
        for number in child_pytest.PARENT_SIGNALS:
            signal.signal(number, {"resend": resend, "returns": returns}[sys.argv[2]])
    try:
        child_pytest.run_in_own_group(
            sys.argv[3:], cwd=Path.cwd(), env=dict(os.environ), timeout=3600,
        )
    except child_pytest.ParentSignalled as error:
        print("ParentSignalled", error.signal, flush=True)
        sys.exit(3)
    """
)

#: How long the family may take to start under the parent: a liveness bound.
STARTUP_SECONDS = 60


def _started_grandchild(pid_file, parent: subprocess.Popen, log) -> int:
    """The grandchild's pid, once the family has written it."""
    deadline = time.monotonic() + STARTUP_SECONDS
    while True:
        try:
            text = pid_file.read_text(encoding="utf-8")
        except FileNotFoundError:
            text = ""
        if text:
            return int(text)
        assert parent.poll() is None, log.read_text(encoding="utf-8")
        assert time.monotonic() < deadline, log.read_text(encoding="utf-8")
        time.sleep(0.05)


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")
@pytest.mark.timeout(STARTUP_SECONDS + 60)
@pytest.mark.parametrize(
    ("number", "handler", "returncode", "printed"),
    [
        pytest.param(number, mode, -number, "", id=f"{number.name}-{mode}")
        for number in child_pytest.PARENT_SIGNALS for mode in ("default", "resend")
    ] + [
        pytest.param(
            signal.SIGTERM, "returns", 3,
            f"handled {signal.SIGTERM.value}\nParentSignalled {signal.SIGTERM.value}\n",
            id="SIGTERM-returns",
        ),
    ],
)
def test_a_signal_to_the_parent_ends_the_childs_group(
    tmp_path, number, handler, returncode, printed,
):
    """The child left the parent's process group, so a signal sent to that
    group (coreutils ``timeout`` sends SIGTERM, a closed terminal SIGHUP)
    reaches the parent only. The parent ends the child's group before the
    signal ends it, and still ends of the signal as it would have."""
    command, pid_file = _sleeping_family(tmp_path, "wait")
    script = tmp_path / "parent.py"
    script.write_text(PARENT, encoding="utf-8")
    log = tmp_path / "parent.log"
    with log.open("wb") as stream:
        parent = subprocess.Popen(
            [sys.executable, str(script), child_pytest.__file__, handler, *command],
            cwd=tmp_path, env=child_pytest_env(), stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT,
        )
    try:
        grandchild = _started_grandchild(pid_file, parent, log)
        os.kill(parent.pid, number)
        ended = parent.wait(timeout=GROUP_REAP_SECONDS + 30)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()

    assert (ended, log.read_text(encoding="utf-8")) == (returncode, printed)
    _assert_gone(grandchild)


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")
@pytest.mark.timeout(60)
def test_the_signal_handlers_are_put_back():
    before = {number: signal.getsignal(number) for number in child_pytest.PARENT_SIGNALS}

    run_in_own_group(
        [sys.executable, "-c", "pass"], cwd=PROJECT_ROOT, env=child_pytest_env(), timeout=30,
    )

    assert {number: signal.getsignal(number) for number in before} == before


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")
@pytest.mark.timeout(60)
def test_off_the_main_thread_the_child_still_runs(tmp_path):
    """Handlers cannot be set there; the call runs without them."""
    results = []

    def run():
        try:
            results.append(run_in_own_group(
                [sys.executable, "-c", "print('ran')"],
                cwd=tmp_path, env=child_pytest_env(), timeout=30,
            ))
        except BaseException as error:  # noqa: BLE001 - reported by the assert
            results.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()

    assert [(result.returncode, result.stdout) for result in results] == [(0, "ran\n")], results


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")
@pytest.mark.timeout(60)
def test_a_surviving_group_reports_the_childs_output(tmp_path, monkeypatch):
    """The output is read before the stream is closed, not lost with it."""
    monkeypatch.setattr(child_pytest, "GROUP_REAP_SECONDS", 0.1)
    monkeypatch.setattr(child_pytest, "_live_members", lambda group: [-1])

    with pytest.raises(ChildGroupSurvived) as survived:
        run_in_own_group(
            [sys.executable, "-c", "print('started')"],
            cwd=tmp_path, env=child_pytest_env(), timeout=30,
        )

    assert survived.value.output == "started\n"
    assert survived.value.__notes__ == ["output of the child:\nstarted\n"]


def test_the_child_pytest_runs_in_its_own_group(tmp_path, monkeypatch):
    """Every caller of ``run_child_pytest`` gets the group's cleanup."""
    seen = []

    def record(command, **kwargs):
        seen.append(kwargs)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(child_pytest, "run_in_own_group", record)

    run_child_pytest(
        tmp_path, conftest="", test_file="test_x.py", source="", args=[], timeout=7,
    )

    assert [(kwargs["cwd"], kwargs["timeout"]) for kwargs in seen] == [(tmp_path, 7)]
