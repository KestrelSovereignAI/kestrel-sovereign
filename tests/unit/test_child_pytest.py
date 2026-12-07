"""A child pytest takes nothing from the session that starts it (#3669)."""

import os
import subprocess
import sys
import textwrap
import time

import pytest

from tests.shared import child_pytest
from tests.shared.child_pytest import (
    CI_VARIABLES,
    PROJECT_ROOT,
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


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")
@pytest.mark.timeout(60)
def test_a_timeout_leaves_no_grandchild_of_the_child_running(tmp_path):
    """The xdist worker of #4358: its controller is killed, and so is it."""
    command, pid_file = _sleeping_family(tmp_path, "wait")

    with pytest.raises(subprocess.TimeoutExpired) as expired:
        run_in_own_group(command, cwd=tmp_path, env=child_pytest_env(), timeout=3)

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
