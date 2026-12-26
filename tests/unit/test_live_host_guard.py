"""No test can reach the operator's live host (#4605).

Three guards (``tests/shared/live_host_guard.py``): the host port a registry
that names none gets is the session's, not :8888; a stop or orphan reap under
a test session refuses to signal a process the session did not start; and a
real ``kestrel`` child is refused unless the test opts in.

Every test here is safe with its guard removed. The "foreign" process the
signal guard must refuse is one this test starts and lets init adopt: to the
guard it is any other process on the machine, but losing it costs nothing. The
spawn tests start ``/bin/echo`` under a ``kestrel`` argv, so a guard that let
one through would run ``echo``, never the CLI.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time
import xml.etree.ElementTree as ElementTree

import psutil
import pytest
import toml

from kestrel_sovereign import cli
from kestrel_sovereign.cli_lifecycle import (
    PortReapResult,
    _python_module_command,
    _reap_orphans_on_port,
)
from kestrel_sovereign.multi_agent.config import (
    DEFAULT_HOST_PORT,
    MULTI_AGENT_CONFIG_FILENAME,
    TEST_SESSION_HOST_PORT_ENV,
    HostConfig,
    MultiAgentConfig,
    default_host_port,
    launched_host_registry,
)
from kestrel_sovereign.multi_agent.process_manager import (
    SIGNAL_REFUSED_AUDIT_EVENT,
    TEST_SESSION_PROCESS_ENV,
    ProcessManager,
    SignalOutsideTestSessionError,
    refuse_signal_outside_test_session,
    session_process_marker,
)
from kestrel_sovereign.phoenix_supervisor import (
    PhoenixOwnershipError,
    PhoenixSupervisor,
)
from tests.shared.child_pytest import run_child_pytest
from tests.shared.environment_guard import unset_environment
from tests.shared.live_host_guard import (
    GUARD_ENVIRONMENT,
    SPAWNS_KESTREL_CLI_MARKER,
    KestrelCliSpawnRefused,
    argv_starts_kestrel_cli,
    command_line_starts_kestrel_cli,
    free_port,
    session_guard_environment,
    spawn_of,
)

posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="init adoption and /bin/echo are POSIX"
)

#: How long a helper process may take to appear, be adopted or exit.
SETTLE_SECONDS = 10.0

#: A liveness bound on the child pytest, not a measurement.
SUBPROCESS_TIMEOUT_SECONDS = 120

LOOPBACK = "127.0.0.1"

#: Forks a listener and exits, so init adopts the listener. It exits when its
#: stdin closes, or after the alarm if the test never closes it.
_FOREIGN_LISTENER = textwrap.dedent(
    """
    import os, signal, socket, sys
    if os.fork():
        os._exit(0)
    os.setsid()
    signal.alarm(300)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    sys.stdout.write(f"{os.getpid()} {listener.getsockname()[1]}\\n")
    sys.stdout.flush()
    sys.stdin.read()
    """
)

#: A plain listener: this test's own child, which SIGTERM ends.
_CHILD_LISTENER = textwrap.dedent(
    """
    import signal, socket, sys
    signal.alarm(300)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    sys.stdout.write(f"{listener.getsockname()[1]}\\n")
    sys.stdout.flush()
    sys.stdin.read()
    """
)


@dataclass(frozen=True)
class Listener:
    pid: int
    port: int


def _until(condition, what: str) -> None:
    deadline = time.monotonic() + SETTLE_SECONDS
    while not condition():
        if time.monotonic() >= deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.05)


def _descends_from_this_process(pid: int) -> bool:
    return os.getpid() in {parent.pid for parent in psutil.Process(pid).parents()}


def _gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


@contextmanager
def _foreign_listener() -> Iterator[Listener]:
    """A listener on a port of its own, held by a process init adopted.

    Started by this test, but by ancestry indistinguishable from a process the
    session never started, such as the live host. Nothing here signals it: it
    exits when the test closes its stdin.
    """
    starter = subprocess.Popen(
        [sys.executable, "-c", _FOREIGN_LISTENER],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True,
    )
    pid = None
    try:
        pid_text, port_text = starter.stdout.readline().split()
        pid = int(pid_text)
        starter.wait(timeout=SETTLE_SECONDS)
        _until(lambda: not _descends_from_this_process(pid), "init to adopt the listener")
        yield Listener(pid, int(port_text))
    finally:
        starter.stdin.close()
        starter.stdout.close()
        starter.wait(timeout=SETTLE_SECONDS)
        if pid is not None:
            _until(lambda: _gone(pid), "the foreign listener to exit")


@contextmanager
def _child_listener() -> Iterator[Listener]:
    """A listener held by this test's own child process."""
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD_LISTENER],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True,
    )
    try:
        port = int(child.stdout.readline())
        yield Listener(child.pid, port)
    finally:
        child.stdin.close()
        child.stdout.close()
        child.wait(timeout=SETTLE_SECONDS)


def _assert_untouched(listener: Listener) -> None:
    assert not _gone(listener.pid), "the guard let a signal reach the listener"
    assert ProcessManager.is_port_in_use(listener.port, LOOPBACK)


def _point_the_cli_at(port: int) -> None:
    """Give the CLI's project a registry whose host is on ``port``, and check it.

    Checked before any test here reaches a reap: a registry the CLI did not
    read would leave it on the default port.
    """
    project_dir = cli._get_project_dir()
    (project_dir / MULTI_AGENT_CONFIG_FILENAME).write_text(
        toml.dumps({"host": {"port": port, "bind": LOOPBACK}, "agents": {}}),
        encoding="utf-8",
    )
    registry = launched_host_registry(project_dir)
    assert (registry.host.port, registry.host.bind) == (port, LOOPBACK)
    assert registry.agents == {}


# ---------------------------------------------------------------------------
# The port
# ---------------------------------------------------------------------------


def test_a_registry_that_names_no_port_gets_the_session_port():
    """The CLI's own registry for a temporary project is not on :8888."""
    session_port = int(os.environ[TEST_SESSION_HOST_PORT_ENV])

    assert session_port != DEFAULT_HOST_PORT
    assert HostConfig().port == session_port
    assert MultiAgentConfig().host.port == session_port
    # What ``kestrel terminate`` reads for a project with no multi_agent.toml.
    project_dir = cli._get_project_dir()
    assert not (project_dir / MULTI_AGENT_CONFIG_FILENAME).exists()
    assert launched_host_registry(project_dir).host.port == session_port


def test_a_child_inherits_the_session_port():
    completed = subprocess.run(
        [
            sys.executable, "-c",
            "from kestrel_sovereign.multi_agent.config import HostConfig; "
            "print(HostConfig().port)",
        ],
        capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT_SECONDS,
    )

    assert completed.returncode == 0, completed.stderr
    assert int(completed.stdout) == int(os.environ[TEST_SESSION_HOST_PORT_ENV])


def test_without_the_seam_the_default_is_the_production_port(monkeypatch):
    unset_environment(monkeypatch, TEST_SESSION_HOST_PORT_ENV)

    assert default_host_port() == DEFAULT_HOST_PORT
    assert HostConfig().port == DEFAULT_HOST_PORT


def test_a_port_the_registry_names_still_wins():
    assert HostConfig(port=9999).port == 9999


@pytest.mark.parametrize(
    "value", [str(DEFAULT_HOST_PORT), "not-a-port", "", "80", "70000"]
)
def test_the_seam_refuses_a_value_that_is_not_a_port_off_the_default(
    monkeypatch, value
):
    """Falling back to :8888 on a bad value would reopen the door."""
    monkeypatch.setenv(TEST_SESSION_HOST_PORT_ENV, value)

    with pytest.raises(ValueError, match=TEST_SESSION_HOST_PORT_ENV):
        default_host_port()
    with pytest.raises(ValueError, match=TEST_SESSION_HOST_PORT_ENV):
        HostConfig()


def test_the_seam_reads_the_environment_it_is_given():
    assert default_host_port(environ={}) == DEFAULT_HOST_PORT
    assert default_host_port(environ={TEST_SESSION_HOST_PORT_ENV: "12345"}) == 12345


# ---------------------------------------------------------------------------
# The signal
# ---------------------------------------------------------------------------


def test_conftest_names_this_process_as_the_session():
    assert os.environ[TEST_SESSION_PROCESS_ENV] == session_process_marker(
        os.getpid(), ProcessManager.process_start_time(os.getpid())
    )


@posix_only
def test_the_real_stop_path_refuses_to_reap_a_host_this_session_did_not_start(
    live_host_guard_refusals,
):
    """Acceptance (#4605): ``kestrel terminate``, unpatched, against a host
    port held by a process the session did not start."""
    with _foreign_listener() as foreign:
        _point_the_cli_at(foreign.port)
        args = cli.build_parser().parse_args(["terminate"])

        with pytest.raises(SignalOutsideTestSessionError) as refused:
            cli.cmd_terminate(args)

        assert refused.value.pid == foreign.pid
        assert "does not descend from the test session's process" in str(refused.value)
        _assert_untouched(foreign)
    refusals = live_host_guard_refusals.drain()
    assert [refusal.what for refusal in refusals] == ["signal"]


@posix_only
def test_the_real_restart_path_refuses_before_it_starts_anything(
    live_host_guard_refusals, monkeypatch,
):
    """``kestrel restart`` reaps through the same terminate. ``cmd_start`` is
    replaced only so that a broken guard cannot start a real host."""
    monkeypatch.setattr(
        cli, "cmd_start", lambda args: pytest.fail("restart got past terminate")
    )
    with _foreign_listener() as foreign:
        _point_the_cli_at(foreign.port)
        args = cli.build_parser().parse_args(["restart"])

        with pytest.raises(SignalOutsideTestSessionError):
            cli.cmd_restart(args)

        _assert_untouched(foreign)


@posix_only
def test_the_reap_refuses_a_listener_this_session_did_not_start(
    live_host_guard_refusals,
):
    with _foreign_listener() as foreign:
        with pytest.raises(SignalOutsideTestSessionError):
            _reap_orphans_on_port(foreign.port, "host", False, LOOPBACK)
        _assert_untouched(foreign)


@posix_only
def test_kill_process_refuses_a_process_this_session_did_not_start(
    live_host_guard_refusals,
):
    """The wiring: the one signalling primitive asks the guard first."""
    with _foreign_listener() as foreign:
        with pytest.raises(SignalOutsideTestSessionError):
            ProcessManager.kill_process(foreign.pid)
        _assert_untouched(foreign)


@posix_only
def test_phoenix_reconcile_refuses_a_foreign_port_holder_without_signalling_it(
    tmp_path,
):
    """Phoenix reconcile no longer reaps by port at all (#4668).

    A holder of the configured port is refused by name, whoever it is, and
    left running; the session guard is not what spares it.
    """
    with _foreign_listener() as foreign:
        supervisor = PhoenixSupervisor(
            working_dir=tmp_path / "phoenix",
            port=foreign.port,
            grpc_port=free_port(),
        )
        with pytest.raises(PhoenixOwnershipError, match=str(foreign.port)):
            supervisor.reconcile_storage_conflict()
        _assert_untouched(foreign)


@posix_only
def test_a_listener_this_session_started_is_still_reaped():
    """The guard narrows what a test may signal; it does not stop the reap."""
    with _child_listener() as child:
        result = _reap_orphans_on_port(child.port, "host", False, LOOPBACK)
        _until(lambda: _gone(child.pid), "the reaped child to exit")

    assert result is PortReapResult.RELEASED


def test_the_session_process_itself_is_never_signalled(live_host_guard_refusals):
    with pytest.raises(SignalOutsideTestSessionError, match=f"PID {os.getpid()}"):
        refuse_signal_outside_test_session(os.getpid())


def test_a_child_inherits_the_signal_guard():
    """A ``kestrel`` child's own reap is held to the session too."""
    completed = subprocess.run(
        [
            sys.executable, "-c",
            "import os\n"
            "from kestrel_sovereign.multi_agent.process_manager import "
            "refuse_signal_outside_test_session as refuse\n"
            "refuse(os.getppid())\n",
        ],
        capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT_SECONDS,
    )

    assert completed.returncode != 0
    assert "SignalOutsideTestSessionError" in completed.stderr


def test_without_the_marker_nothing_is_refused(monkeypatch):
    """Production: no test session, no guard."""
    unset_environment(monkeypatch, TEST_SESSION_PROCESS_ENV)

    assert refuse_signal_outside_test_session(os.getpid()) is None


@pytest.mark.parametrize(
    "marker", ["", "garbage", "123", "@1.0", "x@1.0", "-1@1.0", "123@nan", "123@0"]
)
def test_a_malformed_marker_refuses_every_signal(
    monkeypatch, live_host_guard_refusals, marker
):
    monkeypatch.setenv(TEST_SESSION_PROCESS_ENV, marker)
    with _child_listener() as child:
        with pytest.raises(SignalOutsideTestSessionError, match="does not name a process"):
            refuse_signal_outside_test_session(child.pid)


def test_a_marker_whose_process_was_replaced_refuses(
    monkeypatch, live_host_guard_refusals
):
    """A recycled PID cannot stand in for the session's process."""
    started_at = ProcessManager.process_start_time(os.getpid())
    monkeypatch.setenv(
        TEST_SESSION_PROCESS_ENV, session_process_marker(os.getpid(), started_at - 500)
    )
    with _child_listener() as child:
        with pytest.raises(SignalOutsideTestSessionError, match="is not the test session's process"):
            refuse_signal_outside_test_session(child.pid)


def test_a_process_that_has_exited_is_not_refused():
    """Nothing is there to signal; the signal itself reports that."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(timeout=SETTLE_SECONDS)

    assert refuse_signal_outside_test_session(child.pid) is None


def test_every_refusal_is_audited(live_host_guard_refusals):
    """So a refusal a broad ``except`` swallows still fails the test."""
    try:
        refuse_signal_outside_test_session(os.getpid())
    except SignalOutsideTestSessionError:
        pass

    refusals = live_host_guard_refusals.drain()
    assert len(refusals) == 1
    assert refusals[0].what == "signal"
    assert refusals[0].detail.startswith(f"PID {os.getpid()}:")


# ---------------------------------------------------------------------------
# The child
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sequence", [list, tuple], ids=["list", "tuple"])
@pytest.mark.parametrize(
    "argv",
    [
        # ``kestrel update``'s fresh-interpreter continuation (#3702).
        _python_module_command(["update", "--no-pull"]),
        # The restart coordinator, with and without ``kestrel`` on PATH.
        ["/opt/venv/bin/kestrel", "restart"],
        [sys.executable, "-m", "kestrel_sovereign.cli", "restart"],
        # ``scripts/ci/clean_install_local.py``.
        ["uv", "run", "kestrel", "start"],
        ["C:\\venv\\Scripts\\kestrel.exe", "update"],
        [sys.executable, "-Pm", "kestrel_sovereign.cli", "update"],
        [sys.executable, "-mkestrel_sovereign.cli", "update"],
        ["/bin/sh", "-c", "cd /tmp && kestrel restart"],
        ["bash", "-lc", "PYTHONPATH=x python -P -m kestrel_sovereign.cli update"],
        ["setsid", "kestrel", "restart"],
        ["timeout", "30", "kestrel", "restart"],
        ["nice", "-n", "5", "kestrel", "stop"],
        ["xargs", "kestrel"],
    ],
)
def test_every_way_to_start_the_cli_is_recognised(argv, sequence):
    """An audit event hands the argv over as a list or as a tuple."""
    assert argv_starts_kestrel_cli(sequence(argv))


@pytest.mark.parametrize(
    "argv",
    [
        [],
        [sys.executable, "-m", "kestrel_sovereign.server"],
        [sys.executable, "-c", "import kestrel_sovereign.cli"],
        ["/bin/echo", "kestrel"],
        ["kestrel-talon", "claim"],
        ["git", "commit", "-m", "kestrel"],
        ["/bin/sh", "-c", "echo kestrel"],
        ["/bin/sh", "script.sh"],
    ],
)
def test_other_programs_are_not_mistaken_for_the_cli(argv):
    assert not argv_starts_kestrel_cli(argv)


@pytest.mark.parametrize(
    ("line", "starts_the_cli"),
    [
        # A POSIX split reads each backslash as an escape and loses the path.
        (r"C:\venv\Scripts\kestrel.exe restart", True),
        (r'"C:\Program Files\venv\Scripts\kestrel.exe" restart', True),
        (r"C:\venv\Scripts\python.exe -P -m kestrel_sovereign.cli update", True),
        (r"C:\venv\Scripts\python.exe -c pass", False),
    ],
)
def test_a_windows_command_line_is_read_as_windows_splits_it(line, starts_the_cli):
    """On Windows the audit hook gets the argv joined into one string."""
    assert command_line_starts_kestrel_cli(line, posix=False) is starts_the_cli


def test_every_spawn_event_is_read():
    environment = {"A": "1"}
    assert spawn_of(
        "subprocess.Popen", ("/bin/echo", ["kestrel", "x"], None, environment)
    ).starts_kestrel_cli()
    assert spawn_of("os.posix_spawn", ("/bin/echo", ["kestrel"], environment)).starts_kestrel_cli()
    assert spawn_of("os.exec", (b"/v/bin/kestrel", [b"x"], None)).starts_kestrel_cli()
    assert spawn_of("os.spawn", (0, "/v/bin/kestrel", ["x"], None)).starts_kestrel_cli()
    assert spawn_of("os.system", (b"kestrel restart",)).starts_kestrel_cli()
    assert not spawn_of("os.system", (b"echo kestrel",)).starts_kestrel_cli()
    assert spawn_of("open", ("/tmp/x", "r", 0)) is None


@posix_only
def test_an_unmarked_test_cannot_start_the_cli(live_host_guard_refusals):
    """Acceptance (#4605): refused, naming the guard and the way to opt in."""
    with pytest.raises(KestrelCliSpawnRefused) as refused:
        subprocess.run(
            _python_module_command(["update"]), executable="/bin/echo",
            capture_output=True,
        )

    message = str(refused.value)
    assert "tests/shared/live_host_guard.py" in message
    assert SPAWNS_KESTREL_CLI_MARKER in message
    assert [refusal.what for refusal in live_host_guard_refusals.drain()] == [
        "kestrel child"
    ]


@posix_only
def test_every_spawn_route_is_guarded(live_host_guard_refusals):
    """The console script, ``os.posix_spawn`` and the asyncio subprocesses."""
    with pytest.raises(KestrelCliSpawnRefused):
        subprocess.run(["kestrel", "restart"], executable="/bin/echo", capture_output=True)
    with pytest.raises(KestrelCliSpawnRefused):
        os.posix_spawn("/bin/echo", ["kestrel", "restart"], os.environ)

    async def spawn():
        return await asyncio.create_subprocess_exec(
            "kestrel", "restart", executable="/bin/echo",
            stdout=asyncio.subprocess.DEVNULL,
        )

    with pytest.raises(KestrelCliSpawnRefused):
        asyncio.run(spawn())


@posix_only
@pytest.mark.spawns_kestrel_cli
def test_a_marked_test_may_start_the_cli():
    completed = subprocess.run(
        ["kestrel", "restart"], executable="/bin/echo",
        capture_output=True, text=True, check=True,
    )

    assert completed.stdout == "restart\n"


@posix_only
@pytest.mark.spawns_kestrel_cli
def test_a_marked_child_must_keep_the_guard_environment(live_host_guard_refusals):
    """A scrubbed environment would take the child out from under the guards."""
    with pytest.raises(KestrelCliSpawnRefused, match=" lacks " + ", ".join(GUARD_ENVIRONMENT)):
        subprocess.run(
            ["kestrel", "restart"], executable="/bin/echo",
            env={"PATH": "/usr/bin:/bin"}, capture_output=True,
        )
    completed = subprocess.run(
        ["kestrel", "restart"], executable="/bin/echo",
        env={"PATH": "/usr/bin:/bin", **session_guard_environment()},
        capture_output=True, text=True, check=True,
    )

    assert completed.stdout == "restart\n"


#: Installed as ``tests/conftest.py`` installs it.
CHILD_CONFTEST = textwrap.dedent(
    """
    from tests.shared.live_host_guard import register


    def pytest_configure(config):
        register(config)
    """
)

#: Each probe starts ``/bin/echo`` under a ``kestrel`` argv.
PROBE = textwrap.dedent(
    f"""
    import subprocess
    import sys

    import pytest


    def echo_as_kestrel():
        return subprocess.run(
            ["kestrel", "restart"], executable="/bin/echo",
            capture_output=True, text=True, check=True,
        )


    def test_unmarked_spawn():
        echo_as_kestrel()


    def test_swallowed_spawn():
        try:
            echo_as_kestrel()
        except Exception:
            pass


    def test_swallowed_signal_refusal():
        sys.audit({SIGNAL_REFUSED_AUDIT_EVENT!r}, 1, "probe reason")


    @pytest.fixture(scope="module")
    def swallowed_outside_a_test():
        try:
            echo_as_kestrel()
        except Exception:
            pass


    def test_after_a_fixture_swallowed_a_refusal(swallowed_outside_a_test):
        pass


    @pytest.mark.{SPAWNS_KESTREL_CLI_MARKER}
    def test_marked_spawn():
        assert echo_as_kestrel().stdout == "restart\\n"
    """
)


@posix_only
@pytest.mark.timeout(SUBPROCESS_TIMEOUT_SECONDS + 15)
def test_a_test_that_starts_the_cli_fails_even_when_it_swallows_the_refusal(tmp_path):
    """Acceptance (#4605), through a real pytest run of the plugin."""
    completed = run_child_pytest(
        tmp_path,
        conftest=CHILD_CONFTEST,
        test_file="test_probe.py",
        source=PROBE,
        args=["test_probe.py", "--junitxml=report.xml"],
        timeout=SUBPROCESS_TIMEOUT_SECONDS,
    )

    # A test that fails and then errors at teardown has two entries.
    outcomes: dict[str, set[str]] = {}
    for case in ElementTree.parse(tmp_path / "report.xml").iter("testcase"):
        outcomes.setdefault(case.get("name"), set()).update(
            child.tag for child in case if child.tag in ("error", "failure")
        )
    assert outcomes == {
        # The refusal fails the call, and the recorded refusal its teardown.
        "test_unmarked_spawn": {"failure", "error"},
        "test_swallowed_spawn": {"error"},
        "test_swallowed_signal_refusal": {"error"},
        # Recorded before the test began, so no teardown could see it.
        "test_after_a_fixture_swallowed_a_refusal": {"error"},
        "test_marked_spawn": set(),
    }, completed.stdout
    assert "refused to start a real kestrel CLI child" in completed.stdout
    assert "swallowed on its way up" in completed.stdout
    assert "refused something outside any test" in completed.stdout
    assert "PID 1: probe reason" in completed.stdout
