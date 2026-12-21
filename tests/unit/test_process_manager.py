"""
Unit tests for the Kestrel ProcessManager.

Tests process lifecycle, agent registration, status tracking, and log reading.
The scoped real-process cases own and join their original children and pipes.
"""

import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kestrel_sovereign.multi_agent.config import (
    MultiAgentConfig,
    LocalAgentConfig,
    RemoteAgentConfig,
)
from kestrel_sovereign.multi_agent import process_manager
from kestrel_sovereign.multi_agent.process_manager import (
    ProcessManager,
    AgentProcess,
    PidStatus,
)
from kestrel_sovereign.a2a.did_registry import (
    A2A_PEER_IDENTITY_DOCUMENTS_ENV,
    A2A_PEER_IDENTITY_DOCUMENTS_FILE_ENV,
    A2A_PEER_IDENTITY_DOCUMENTS_SHA256_ENV,
    A2A_PEER_IDENTITY_ROOTS_ENV,
    A2A_PEER_STABLE_AGENT_ID_FIELD,
    install_process_a2a_did_resolver,
)
from kestrel_sovereign.config import (
    SEMANTIC_CAPABILITIES_CONFIGURED_ENV,
    SEMANTIC_CAPABILITIES_CONFIG_ENV,
    SEMANTIC_INFERENCE_CONFIG_ENV,
)
from kestrel_sovereign.host_features.storage import (
    DERIVED_HOST_DB_PATH_ENV,
    HOST_DB_LEGACY_PATH_ENV,
    HOST_DB_PATH_ENV,
    HOST_DB_PREVIOUS_DEFAULT_ENV,
    HOST_DB_USES_DEFAULT_ENV,
    HOST_FEATURE_DB_FILENAME,
    resolve_host_database_launch_context,
)


# -----------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------

@pytest.fixture
def owned_detached_process(monkeypatch):
    """Retain native Popen custody for only this test's detached children.

    Production intentionally returns a durable PID to its exiting launcher.
    These tests are not exiting launchers: they must retain and join the real
    child rather than dropping its Popen object while it is still running.
    """
    original_popen = subprocess.Popen

    def retire(child):
        if child.poll() is None:
            child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            # Recover only this original child, and still fail the test if
            # ordinary termination did not physically finish in its budget.
            child.kill()
            child.wait(timeout=5)
            raise

    with ExitStack() as stack:
        def launch(*args, **kwargs):
            child = original_popen(*args, **kwargs)
            stack.callback(retire, child)
            return child

        monkeypatch.setattr(process_manager.subprocess, "Popen", launch)
        yield


@pytest.fixture
def project_dir(tmp_path, monkeypatch):
    """Create a project directory with agent data directories."""
    monkeypatch.delenv("KESTREL_API_KEY", raising=False)
    # An operator's exported governing-source settings (#2553) are not this
    # project's: the offline shell refuses one its launch environment lacks
    # (#3451), and tests that fake ``spawned_agent_env`` do not inherit it.
    monkeypatch.delenv("KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH", raising=False)
    monkeypatch.delenv("KESTREL_SOVEREIGN_TRUST_ROOT_PATH", raising=False)
    # Create agent directories
    claw_dir = tmp_path / "agent_data" / "claw"
    claw_dir.mkdir(parents=True)
    (claw_dir / "kestrel_prime.db").touch()

    testbot_dir = tmp_path / "agent_data" / "testbot"
    testbot_dir.mkdir(parents=True)
    (testbot_dir / "kestrel_prime.db").touch()

    # Most managed-child tests deliberately have no co-resident sovereign
    # credential. Individual standalone/refusal cases install one explicitly.
    (tmp_path / ".env").write_text("")

    return tmp_path


@pytest.fixture
def multi_agent_config():
    """Create a multi_agent config with local and remote agents."""
    return MultiAgentConfig(
        agents={
            "claw": LocalAgentConfig(
                data_dir=Path("agent_data/claw"), port=8801, autostart=True,
            ),
            "testbot": LocalAgentConfig(
                data_dir=Path("agent_data/testbot"), port=8802, autostart=False,
            ),
            "remote": RemoteAgentConfig(url="https://example.com"),
        }
    )


@pytest.fixture
def pm(project_dir):
    """Create a ProcessManager for the temp project directory."""
    return ProcessManager(project_dir)


# -----------------------------------------------------------------------
# Constructor tests
# -----------------------------------------------------------------------

class TestProcessManagerInit:
    """Test ProcessManager initialization."""

    def test_init_resolves_project_dir(self, tmp_path):
        """Project dir is stored as resolved absolute path."""
        pm = ProcessManager(tmp_path)
        assert pm.project_dir.is_absolute()
        assert pm.project_dir == tmp_path.resolve()

    def test_init_empty_agents(self, tmp_path):
        """Fresh ProcessManager has no agents."""
        pm = ProcessManager(tmp_path)
        assert pm.agents == {}


# -----------------------------------------------------------------------
# Static helper tests
# -----------------------------------------------------------------------

class TestStaticHelpers:
    """Test static utility methods."""

    def test_is_port_in_use_unused(self):
        """Port 0 (special) should not be in use."""
        assert ProcessManager.is_port_in_use(0) is False

    def test_is_process_running_self(self):
        """Current process should be detected as running."""
        assert ProcessManager.is_process_running(os.getpid()) is True

    def test_is_process_running_dead(self):
        """Non-existent PID should not be running."""
        assert ProcessManager.is_process_running(999999) is False

    def test_read_write_clear_pid(self, tmp_path):
        """PID file round-trip: write, read, clear.

        Written for a process that actually exists. A PID file names a running
        process, and ``read_pid`` deliberately withholds a number that names
        nothing — so a made-up integer would exercise the stale path rather
        than the round-trip this is about (#2995).
        """
        pid_file = tmp_path / "test.pid"

        # Not exists
        assert ProcessManager.read_pid(pid_file) is None

        # Write and read
        ProcessManager.write_pid(pid_file, os.getpid())
        assert pid_file.exists()
        assert ProcessManager.read_pid(pid_file) == os.getpid()

        # Clear
        ProcessManager.clear_pid(pid_file)
        assert not pid_file.exists()
        assert ProcessManager.read_pid(pid_file) is None

    def test_a_pid_naming_no_live_process_is_not_handed_back(self, tmp_path):
        """A number that names nothing must not reach a caller.

        Every caller of ``read_pid`` went on to probe or signal what it
        returned, so handing back a PID whose process is gone is how a stale
        file got treated as a running agent — and, after reuse, how an
        unrelated process got signalled (#2987).
        """
        pid_file = tmp_path / "dead.pid"
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()

        ProcessManager.write_pid(pid_file, dead.pid)
        record = ProcessManager.read_pid_record(pid_file)

        assert record.status is PidStatus.STALE
        assert record.is_running is False
        assert ProcessManager.read_pid(pid_file) is None
        # The file itself is left alone: deciding to remove a record is the
        # caller's call, not the reader's.
        assert pid_file.exists()

    def test_a_recycled_pid_is_not_the_process_that_was_recorded(self, tmp_path):
        """The case no command-line match can catch.

        Two Kestrel checkouts on one machine are identical by argv, and a
        reused number is identical by number. The start instant is the only
        thing that differs, and it is why it is recorded.
        """
        pid_file = tmp_path / "recycled.pid"
        ProcessManager.write_pid(pid_file, os.getpid())

        payload = json.loads(pid_file.read_text())
        assert "started_at" in payload, "the identity field must be recorded"
        # Same number, but the recorded instant belongs to an earlier process.
        payload["started_at"] -= 500
        pid_file.write_text(json.dumps(payload))

        record = ProcessManager.read_pid_record(pid_file)
        assert record.status is PidStatus.STALE
        assert ProcessManager.read_pid(pid_file) is None

    def test_a_legacy_bare_integer_is_undecidable_but_still_counts_as_running(
        self, tmp_path
    ):
        """Files written before #2995 record a number and nothing else.

        Something IS running under it, so calling it stopped would wave a
        guard straight past a live agent; but nothing proves it is ours, so
        calling it LIVE would license signalling it. Undecidable is the honest
        answer, and it is not the same as either.
        """
        pid_file = tmp_path / "legacy.pid"
        pid_file.write_text(str(os.getpid()))

        record = ProcessManager.read_pid_record(pid_file)
        assert record.status is PidStatus.UNDECIDABLE
        assert record.is_running is True
        assert ProcessManager.read_pid(pid_file) == os.getpid()

    def test_a_signal_is_withheld_when_the_pid_changed_hands(self):
        """The gap between reading a PID file and signalling is the hazard.

        After an OOM, a `kill -9` or a reboot the number is free for the OS to
        reuse, and the old path signalled whatever now held it — so
        `kestrel terminate --force` could SIGKILL an unrelated process (#2987).
        """
        victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        time.sleep(0.4)
        try:
            actual = ProcessManager.process_start_time(victim.pid)
            assert actual is not None

            # The identity of a process that held this number earlier.
            sent = ProcessManager.kill_process(
                victim.pid, force=True, started_at=actual - 500
            )
            time.sleep(0.3)
            assert sent is False
            assert ProcessManager.is_process_running(victim.pid), (
                "a process that was never ours was signalled anyway"
            )

            # With the identity it actually has, the signal goes through.
            assert ProcessManager.kill_process(
                victim.pid, force=True, started_at=actual
            ) is True
        finally:
            victim.kill()
            victim.wait()

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="PID 1 is a POSIX convention; Windows uses 0 and 4 and has no PID 1",
    )
    def test_a_process_owned_by_another_user_is_not_reported_dead(self):
        """`os.kill(pid, 0)` raises PermissionError for another user's process.

        Every OSError mapped to False, so a live process read as stopped.
        PID 1 is the deterministic POSIX case: always running, never ours.
        """
        assert ProcessManager.is_process_running(1) is True

    def test_an_unreaped_zombie_is_not_a_live_record(self, tmp_path):
        """`create_time()` still answers for a zombie, but it has exited.

        Classifying it LIVE would put the record and ``is_process_running`` in
        direct disagreement about the same PID, and the status and guard paths
        trust the record — so an exited agent would read as online and block
        maintenance until somebody reaped it.
        """
        if sys.platform == "win32":
            pytest.skip("zombies are a POSIX process state")
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        time.sleep(0.3)
        pid_file = tmp_path / "zombie.pid"
        ProcessManager.write_pid(pid_file, child.pid)

        child.kill()
        time.sleep(0.5)
        # Deliberately not reaped: that is the condition under test.
        try:
            record = ProcessManager.read_pid_record(pid_file)
            assert record.status is PidStatus.STALE
            assert record.is_running is False
            assert ProcessManager.is_process_running(child.pid) is False
        finally:
            child.wait()

    def test_a_file_that_names_no_pid_is_not_reported_running(self, tmp_path):
        """Unreadable is not the same claim as undecidable.

        Undecidable names a PID that IS alive; an empty or malformed file
        establishes no process at all. Reporting the latter as running showed
        an online agent with a PID of ``None``, forced subprocess-mode output,
        and made the guard refuse while ``read_pid`` returned nothing.
        """
        for content in ("", "   ", "not-a-pid", '{"no_pid": true}'):
            pid_file = tmp_path / "bad.pid"
            pid_file.write_text(content)
            record = ProcessManager.read_pid_record(pid_file)
            assert record.status is PidStatus.UNREADABLE, content
            assert record.is_running is False, content
            assert record.pid is None, content
            assert record.needs_cleanup is False, (
                "an unreadable file may name a live host; deleting it would "
                "destroy the only record of it"
            )

    @pytest.mark.parametrize("pid_state", ["running", "exited"])
    @pytest.mark.parametrize(
        "content",
        [
            '{"pid": true}',
            '{"pid": %(pid)d.0}',
            '{"pid": "%(pid)d"}',
            '{"pid": 0}',
            '{"pid": -%(pid)d}',
            '{"pid": %(beyond)d}',
            '{"pid": 1e400}',
            "-%(pid)d",
            "0",
            '{"pid": %(pid)d, "started_at": null}',
            '{"pid": %(pid)d, "started_at": NaN}',
            '{"pid": %(pid)d, "started_at": Infinity}',
            '{"pid": %(pid)d, "started_at": -Infinity}',
            '{"pid": %(pid)d, "started_at": 1e400}',
            '{"pid": %(pid)d, "started_at": 1' + "0" * 400 + "}",
            '{"pid": %(pid)d, "started_at": "1.0"}',
            '{"pid": %(pid)d, "started_at": true}',
            '{"pid": %(pid)d, "started_at": 0}',
            '{"pid": %(pid)d, "started_at": -1.0}',
        ],
        ids=[
            "bool-pid",
            "float-pid",
            "string-pid",
            "zero-pid",
            "negative-pid",
            "pid-beyond-platform-range",
            "overflowing-pid",
            "negative-bare-pid",
            "zero-bare-pid",
            "null-started-at",
            "nan-started-at",
            "infinite-started-at",
            "negative-infinite-started-at",
            "overflowing-started-at",
            "overflowing-integer-started-at",
            "string-started-at",
            "bool-started-at",
            "zero-started-at",
            "negative-started-at",
        ],
    )
    def test_a_value_that_is_not_one_is_unreadable_never_stale(
        self, tmp_path, content, pid_state
    ):
        """A damaged record proves neither that its process lives nor that it is gone.

        ``NaN`` or an infinity compared with a live process's start time made
        this process read as another one, and a PID that no process table
        issues read as absent: either way STALE, which the launcher clears
        and the guards read as stopped (#3522).
        """
        if pid_state == "running":
            pid = os.getpid()
        else:
            dead = subprocess.Popen([sys.executable, "-c", "pass"])
            dead.wait()
            pid = dead.pid
        pid_file = tmp_path / "damaged.pid"
        pid_file.write_text(
            content.replace("%(pid)d", str(pid)).replace(
                "%(beyond)d", str(process_manager._MAX_PID + 1)
            )
        )

        record = ProcessManager.read_pid_record(pid_file)

        assert record.status is PidStatus.UNREADABLE
        assert record.pid is None
        assert record.needs_cleanup is False
        assert record.is_running is False

    def test_a_record_with_no_start_time_is_judged_by_its_pid_alone(self, tmp_path):
        """``write_pid`` omits a start time it cannot read: not a damaged record.

        It reads as a legacy file does: stale once nothing runs as its PID.
        """
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        pid_file = tmp_path / "unidentified.pid"
        pid_file.write_text(json.dumps({"pid": dead.pid}))

        record = ProcessManager.read_pid_record(pid_file)

        assert record.status is PidStatus.STALE
        assert record.started_at is None

    def test_the_recorded_start_time_is_what_reaches_the_caller(self, tmp_path):
        """The record must carry the instant from the FILE.

        A caller that looked the value up again would read whatever holds the
        number now, so a PID reused between the read and the kill would be
        validated against itself and signalled — defeating the check.
        """
        pid_file = tmp_path / "live.pid"
        ProcessManager.write_pid(pid_file, os.getpid())
        recorded = json.loads(pid_file.read_text())["started_at"]

        record = ProcessManager.read_pid_record(pid_file)
        assert record.status is PidStatus.LIVE
        assert record.started_at == pytest.approx(recorded)

    def test_a_process_we_cannot_inspect_is_undecidable_not_stale(self, tmp_path):
        """"Opaque" and "gone" must not collapse into the same answer.

        psutil raises ``AccessDenied`` for a process owned by another account
        and for anything under a Linux ``hidepid`` mount. Reading that as "no
        such process" makes the record STALE, after which start clears it,
        status shows the host offline, and the encryption backfill mutates the
        database it is serving — every one of those fails open.

        ``AccessDenied`` is raised through a patched ``psutil.Process`` rather
        than produced for real: this test runs unprivileged on a machine whose
        kernel lets it read PID 1, so the condition is not reachable here. The
        exception is the one psutil actually raises, and the branch under test
        is the handler for it.
        """
        import psutil

        pid_file = tmp_path / "opaque.pid"
        ProcessManager.write_pid(pid_file, os.getpid())

        class _Denied:
            def __init__(self, pid):
                pass

            def create_time(self):
                raise psutil.AccessDenied(pid=1)

            def status(self):
                raise psutil.AccessDenied(pid=1)

        with patch.object(psutil, "Process", _Denied):
            record = ProcessManager.read_pid_record(pid_file)

        assert record.status is PidStatus.UNDECIDABLE
        assert record.is_running is True, (
            "an inaccessible process must fail closed — a guard that waves "
            "through a database another process may hold costs more than a "
            "refusal the operator can clear"
        )
        assert record.needs_cleanup is False, (
            "clearing the record of a process we merely cannot inspect "
            "destroys the only pointer to a possibly-live host"
        )

    def test_clear_pid_nonexistent(self, tmp_path):
        """Clearing a non-existent PID file should not raise."""
        ProcessManager.clear_pid(tmp_path / "nope.pid")

    def test_read_pid_invalid_content(self, tmp_path):
        """Invalid PID file content returns None."""
        pid_file = tmp_path / "bad.pid"
        pid_file.write_text("garbage")
        assert ProcessManager.read_pid(pid_file) is None

    def test_agent_pid_file_path(self, tmp_path):
        """Agent PID file is <agent_dir>/agent.pid."""
        assert ProcessManager.agent_pid_file(tmp_path) == tmp_path / "agent.pid"

    def test_agent_log_file_path(self, tmp_path):
        """Agent log file is <agent_dir>/agent.log."""
        assert ProcessManager.agent_log_file(tmp_path) == tmp_path / "agent.log"


# -----------------------------------------------------------------------
# Register agent tests
# -----------------------------------------------------------------------

class TestRegisterAgent:
    """Test agent registration (without starting)."""

    def test_register_agent(self, pm, project_dir):
        """Registering an agent creates an AgentProcess entry."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        ap = pm.register_agent("claw", cfg)

        assert ap.name == "claw"
        assert ap.port == 8801
        assert ap.data_dir == (project_dir / "agent_data" / "claw").resolve()
        assert ap.pid is None  # Not running, no PID file
        assert "claw" in pm.agents

    def test_register_agent_detects_existing_process(self, pm, project_dir):
        """If a PID file exists with a running PID, register picks it up."""
        agent_dir = (project_dir / "agent_data" / "claw").resolve()
        pid_file = ProcessManager.agent_pid_file(agent_dir)

        # Write our own PID (which is running)
        ProcessManager.write_pid(pid_file, os.getpid())

        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        ap = pm.register_agent("claw", cfg)

        assert ap.pid == os.getpid()

    def test_register_agent_ignores_stale_pid(self, pm, project_dir):
        """If PID file has a dead PID, register returns pid=None."""
        agent_dir = (project_dir / "agent_data" / "claw").resolve()
        pid_file = ProcessManager.agent_pid_file(agent_dir)

        # Write a dead PID
        ProcessManager.write_pid(pid_file, 999999)

        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        ap = pm.register_agent("claw", cfg)

        assert ap.pid is None


# -----------------------------------------------------------------------
# Start agent tests
# -----------------------------------------------------------------------

class TestStartAgent:
    """Test starting agent processes (mocked subprocess)."""

    @pytest.mark.parametrize("detach_output", [False, True])
    def test_output_strategy_is_explicit_without_changing_supervisor_default(
        self, pm, project_dir, detach_output
    ):
        cfg = LocalAgentConfig(data_dir=Path("agent_data/claw"), port=8801)
        options = {"detach_output": True} if detach_output else {}
        with (
            patch.object(pm, "_spawn", return_value=12345) as pumped,
            patch.object(pm, "_spawn_detached", return_value=12345) as detached,
        ):
            agent = pm.start_agent("claw", cfg, standalone=True, **options)
        selected, unused = (detached, pumped) if detach_output else (pumped, detached)
        selected.assert_called_once()
        unused.assert_not_called()
        assert agent.pid == 12345
        assert selected.call_args.kwargs["port"] == cfg.port
        assert selected.call_args.args[1]["KESTREL_SERVE_UI"] == "true"
        if detach_output:
            assert "agent_name" not in selected.call_args.kwargs
        else:
            assert selected.call_args.kwargs["agent_name"] == "claw"

    def test_managed_subprocess_refuses_co_resident_sovereign_key(
        self,
        pm,
        project_dir,
    ):
        """A same-UID child must never start beside a readable host key."""

        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        (project_dir / ".env").write_text(
            "KESTREL_API_KEY=host-sovereign-key\n",
            encoding="utf-8",
        )

        with (
            patch("subprocess.Popen") as mock_popen,
            pytest.raises(RuntimeError, match="sovereign credential"),
        ):
            pm.start_agent("claw", cfg)

        mock_popen.assert_not_called()

    def test_start_agent_spawns_process(self, pm, project_dir):
        """Start spawns a subprocess and records PID."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )

        mock_process = MagicMock()
        mock_process.pid = 12345

        with patch("subprocess.Popen", return_value=mock_process) as mock_popen:
            ap = pm.start_agent("claw", cfg, host_bind="127.0.0.1")

        assert ap.pid == 12345
        assert "claw" in pm.agents
        # Verify command includes the in-package ASGI module reference.
        # `kestrel_sovereign.server:app` (not `server:app`) is what survives a
        # pip install — the wheel doesn't ship a top-level server.py.
        cmd = mock_popen.call_args[0][0]
        assert "kestrel_sovereign.server:app" in cmd
        assert "--port" in cmd
        assert "8801" in cmd

    def test_start_agent_sets_agent_bound_env_vars(
        self,
        pm,
        project_dir,
        monkeypatch,
    ):
        """Child storage and export roots both bind to this agent."""
        monkeypatch.delenv("KESTREL_A2A_TRANSPORT_KEY", raising=False)
        monkeypatch.setenv("KESTREL_BASE_URL", "https://process-front-door.test/proxy")
        monkeypatch.setenv("KESTREL_A2A_DISCOVERY_AGENT", "inherited-wrong-recipient")
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )

        mock_process = MagicMock()
        mock_process.pid = 12345

        with patch("subprocess.Popen", return_value=mock_process) as mock_popen:
            pm.start_agent("claw", cfg)

        env = mock_popen.call_args[1]["env"]
        expected_root = (project_dir / "agent_data" / "claw").resolve()
        assert env["KESTREL_DB_PATH"] == str(expected_root)
        assert env["KESTREL_IDENTITY_EXPORT_DIR"] == str(expected_root)
        assert "KESTREL_DATA_DIR" not in env
        assert env["PORT"] == "8801"
        assert env["KESTREL_BASE_URL"] == "https://process-front-door.test/proxy"
        assert env["KESTREL_A2A_DISCOVERY_AGENT"] == "claw"
        assert env["KESTREL_SERVE_UI"] == "false"
        assert env["KESTREL_A2A_TRANSPORT_KEY"]
        assert env["KESTREL_API_KEY"] == ""
        assert env["KESTREL_A2A_TRANSPORT_ONLY"] == "true"
        assert json.loads(env[A2A_PEER_IDENTITY_DOCUMENTS_ENV]) == []
        assert A2A_PEER_IDENTITY_ROOTS_ENV not in env
        persisted_transport_key = project_dir / ".kestrel-a2a-transport.key"
        assert persisted_transport_key.read_text(encoding="utf-8").strip() == (
            env["KESTREL_A2A_TRANSPORT_KEY"]
        )

    def test_standalone_agent_preserves_configured_operator_api_key(
        self,
        pm,
        project_dir,
    ):
        """The explicit solo launch remains operator-facing, not a host peer."""

        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        (project_dir / ".env").write_text(
            "KESTREL_API_KEY=test-key\n",
            encoding="utf-8",
        )
        mock_process = MagicMock(pid=12345)

        with patch("subprocess.Popen", return_value=mock_process) as mock_popen:
            pm.start_agent("claw", cfg, standalone=True)

        env = mock_popen.call_args.kwargs["env"]
        assert env["KESTREL_API_KEY"] == "test-key"
        assert env["KESTREL_A2A_TRANSPORT_ONLY"] == "false"
        assert env["KESTREL_SERVE_UI"] == "true"

    @pytest.mark.parametrize("standalone", [False, True])
    @pytest.mark.parametrize("source", ["environment", "dotenv"])
    def test_a_launched_agent_never_holds_a_delegated_ask_key(
        self, pm, project_dir, monkeypatch, standalone, source
    ):
        """A delegated operator key is a ``kestrel ask`` client credential with
        operator standing: an agent server started from a shell, or a project,
        that holds one gets a blank in its place (#4613)."""

        monkeypatch.delenv("KESTREL_API_KEY", raising=False)
        if source == "environment":
            monkeypatch.setenv("KESTREL_ASK_API_KEY", "delegated-ask-secret")
        else:
            monkeypatch.delenv("KESTREL_ASK_API_KEY", raising=False)
            (project_dir / ".env").write_text(
                "KESTREL_ASK_API_KEY=delegated-ask-secret\n", encoding="utf-8"
            )
        cfg = LocalAgentConfig(data_dir=Path("agent_data/claw"), port=8801)

        with patch("subprocess.Popen", return_value=MagicMock(pid=12345)) as mock_popen:
            pm.start_agent("claw", cfg, standalone=standalone)

        env = mock_popen.call_args.kwargs["env"]
        assert env["KESTREL_ASK_API_KEY"] == ""
        assert "delegated-ask-secret" not in env.values()

    def test_named_agents_share_host_database_resolved_before_agent_override(
        self,
        pm,
        project_dir,
    ):
        """Per-agent primary roots cannot partition fleet Hold state."""

        fleet_root = project_dir / "fleet-data"
        captured = []

        def capture_spawn(_cmd, env, *_args, **_kwargs):
            captured.append(dict(env))
            return 12345 + len(captured)

        configs = {
            "claw": LocalAgentConfig(data_dir="agent_data/claw", port=8801),
            "testbot": LocalAgentConfig(
                data_dir="agent_data/testbot",
                port=8802,
            ),
        }
        with (
            patch.object(
                pm,
                "_load_env",
                return_value={"KESTREL_DB_PATH": str(fleet_root)},
            ),
            patch.object(pm, "_spawn", side_effect=capture_spawn),
        ):
            for name, config in configs.items():
                pm.start_agent(name, config)

        expected_host = str(
            fleet_root / "host-data" / HOST_FEATURE_DB_FILENAME
        )
        assert {env[HOST_DB_PATH_ENV] for env in captured} == {expected_host}
        assert {
            env[DERIVED_HOST_DB_PATH_ENV] for env in captured
        } == {expected_host}
        assert [env["KESTREL_DB_PATH"] for env in captured] == [
            str((project_dir / config.data_dir).resolve())
            for config in configs.values()
        ]

    def test_offline_roster_shell_matches_process_launcher_hold_custody(
        self,
        pm,
        project_dir,
    ):
        """Mutation tripwire: both launchers must use the pre-agent resolver."""

        import kestrel_sovereign.cli as cli_module

        fleet_root = project_dir / "fleet-data"
        launch_env = {
            "KESTREL_DB_PATH": str(fleet_root),
            "KESTREL_DB_BACKEND": "postgres",
            "KESTREL_DATABASE_URL": "postgresql://primary/kestrel",
            "KESTREL_HOLD_BACKEND": "postgres",
            "KESTREL_HOLD_EVIDENCE_DATABASE_URL": (
                "postgresql://evidence/kestrel"
            ),
            "KESTREL_HOLD_PAIR_ID": "4a5581d4-69d2-4dad-b6cf-66a1fdf2a31c",
            "KESTREL_DEPLOYMENT_PERSISTENCE": "durable_sovereign",
        }
        config = LocalAgentConfig(data_dir="agent_data/claw", port=8801)
        roster = MultiAgentConfig(agents={"claw": config})
        captured_process_env = {}
        captured_shell_context = None

        def capture_spawn(_cmd, env, *_args, **_kwargs):
            captured_process_env.update(env)
            return 12345

        async def capture_shell(
            _agent_dir,
            _args,
            *,
            host_database_launch_context,
            constitution_source_descriptor=None,
        ):
            nonlocal captured_shell_context
            captured_shell_context = host_database_launch_context
            return 0

        with (
            patch.object(pm, "_load_env", return_value=dict(launch_env)),
            patch.object(pm, "_spawn", side_effect=capture_spawn),
        ):
            pm.start_agent("claw", config, roster=roster)

        with (
            patch.object(cli_module, "_get_project_dir", return_value=project_dir),
            patch.object(cli_module, "load_project_env"),
            patch.object(cli_module.MultiAgentConfig, "load", return_value=roster),
            patch.object(
                cli_module,
                "_detect_running_agent_server",
                return_value=None,
            ),
            patch.object(
                cli_module,
                "spawned_agent_env",
                return_value=dict(launch_env),
            ),
            patch.object(cli_module, "_run_shell", side_effect=capture_shell),
        ):
            result = cli_module.cmd_shell(
                SimpleNamespace(name="claw", app=None)
            )

        assert result == 0
        assert captured_shell_context is not None
        assert str(captured_shell_context.database_path) == (
            captured_process_env[HOST_DB_PATH_ENV]
        )
        assert captured_shell_context.explicit_override is False
        child_context = resolve_host_database_launch_context(
            env=captured_process_env,
            base_dir=project_dir,
        )
        assert child_context == captured_shell_context
        assert captured_shell_context.backend_env() == {
            name: launch_env[name]
            for name in (
                "KESTREL_DB_BACKEND",
                "KESTREL_DATABASE_URL",
                "KESTREL_HOLD_BACKEND",
                "KESTREL_HOLD_EVIDENCE_DATABASE_URL",
                "KESTREL_HOLD_PAIR_ID",
                "KESTREL_DEPLOYMENT_PERSISTENCE",
            )
        }
        assert captured_process_env[DERIVED_HOST_DB_PATH_ENV] == (
            captured_process_env[HOST_DB_PATH_ENV]
        )
        assert captured_process_env[HOST_DB_USES_DEFAULT_ENV] == "0"
        assert captured_process_env[HOST_DB_PREVIOUS_DEFAULT_ENV] == str(
            captured_shell_context.previous_default
        )
        assert captured_process_env[HOST_DB_LEGACY_PATH_ENV] == str(
            captured_shell_context.legacy_database_path
        )

    def test_start_agent_passes_per_agent_semantic_inference_profile(
        self,
        pm,
        project_dir,
    ):
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"),
            port=8801,
            semantic_inference={
                "enabled": True,
                "rdfs_version": "1.0.0",
                "ontology": {
                    "namespace": "kestrel-test",
                    "version": "1",
                    "content_digest": "sha256:test",
                    "compatibility_profile": "semantic-kb-v1",
                },
            },
        )
        mock_process = MagicMock(pid=12345)

        with patch("subprocess.Popen", return_value=mock_process) as mock_popen:
            pm.start_agent("claw", cfg)

        env = mock_popen.call_args.kwargs["env"]
        assert json.loads(env[SEMANTIC_INFERENCE_CONFIG_ENV]) == cfg.semantic_inference

    def test_start_agent_passes_exact_per_agent_semantic_capabilities(
        self,
        pm,
        project_dir,
    ):
        selection = {
            "mode": "experimental",
            "rdf12": {"capability": "rdf-profile:rdf12-test", "version": "0.1.0"},
            "sparql12": {"capability": "query-profile:sparql12-test", "version": "0.1.0"},
            "shacl12": {"capability": "validation-profile:shacl12-test", "version": "0.1.0"},
            "shape_set": {"identifier": "test-shapes", "version": "0.1.0"},
        }
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"),
            port=8801,
            semantic_capabilities=selection,
        )
        mock_process = MagicMock(pid=12345)

        with patch("subprocess.Popen", return_value=mock_process) as mock_popen:
            pm.start_agent("claw", cfg)

        env = mock_popen.call_args.kwargs["env"]
        assert json.loads(env[SEMANTIC_CAPABILITIES_CONFIG_ENV]) == selection
        assert env[SEMANTIC_CAPABILITIES_CONFIGURED_ENV] == "1"

    def test_start_agent_resolves_explicit_export_override_below_data_dir(
        self,
        pm,
        project_dir,
    ):
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"),
            identity_export_dir=Path("continuity"),
            port=8801,
        )
        mock_process = MagicMock(pid=12345)

        with patch("subprocess.Popen", return_value=mock_process) as mock_popen:
            pm.start_agent("claw", cfg)

        env = mock_popen.call_args[1]["env"]
        assert env["KESTREL_IDENTITY_EXPORT_DIR"] == str(
            (project_dir / "agent_data" / "claw" / "continuity").resolve()
        )

    def test_start_agent_never_exports_peer_writable_identity_roots(
        self,
        pm,
        project_dir,
    ):
        """Export overrides remain destinations, never child trust inputs."""

        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"),
            identity_export_dir=Path("continuity"),
            port=8801,
        )
        peer_cfg = LocalAgentConfig(
            data_dir=Path("agent_data/testbot"),
            identity_export_dir=Path("identity-material"),
            port=8802,
        )
        roster = MultiAgentConfig(agents={"claw": cfg, "testbot": peer_cfg})
        mock_process = MagicMock(pid=12345)

        with (
            patch.object(MultiAgentConfig, "load", return_value=roster),
            patch("subprocess.Popen", return_value=mock_process) as mock_popen,
        ):
            pm.start_agent("claw", cfg)

        env = mock_popen.call_args.kwargs["env"]
        assert json.loads(env[A2A_PEER_IDENTITY_DOCUMENTS_ENV]) == []
        assert A2A_PEER_IDENTITY_ROOTS_ENV not in env

    def test_start_agent_exports_only_launcher_attested_documents(
        self,
        pm,
        project_dir,
    ):
        configs = {
            "claw": LocalAgentConfig(
                data_dir=Path("agent_data/claw"),
                port=8801,
            ),
            "testbot": LocalAgentConfig(
                data_dir=Path("agent_data/testbot"),
                port=8802,
            ),
        }
        roster = MultiAgentConfig(agents=configs)
        roots = {
            name: config.resolve_data_dir(project_dir)
            for name, config in configs.items()
        }
        for name, root in roots.items():
            (root / f"{name}_did.json").write_text("{}", encoding="utf-8")
        documents = {
            name: {
                "id": f"did:web:example.test:{name}",
                "verificationMethod": [
                    {
                        "id": f"did:web:example.test:{name}#key-1",
                        "controller": f"did:web:example.test:{name}",
                        "publicKeyMultibase": "zTest",
                    }
                ],
            }
            for name in configs
        }
        anchors = iter(f"did:web:example.test:{name}" for name in configs)
        mock_process = MagicMock(pid=12345)

        with (
            patch(
                "kestrel_sovereign.identity.local_anchor.read_anchor_agent_did_sync",
                side_effect=anchors,
            ),
            patch(
                "kestrel_sovereign.multi_agent.process_manager."
                "launcher_attested_a2a_verification_document",
                side_effect=[documents[name] for name in configs],
            ) as attest,
            patch("subprocess.Popen", return_value=mock_process) as mock_popen,
        ):
            pm.start_agent("claw", configs["claw"], roster=roster)

        env = mock_popen.call_args.kwargs["env"]
        assert json.loads(env[A2A_PEER_IDENTITY_DOCUMENTS_ENV]) == [
            {
                **documents[name],
                A2A_PEER_STABLE_AGENT_ID_FIELD: documents[name]["id"],
            }
            for name in configs
        ]
        assert A2A_PEER_IDENTITY_ROOTS_ENV not in env
        assert [call.args[0] for call in attest.call_args_list] == [
            roots[name] for name in configs
        ]

    def test_large_hybrid_registry_uses_platform_safe_launch_transport(
        self,
        pm,
        project_dir,
    ):
        """A valid peer fleet must not exceed Windows' per-variable limit."""

        configs = {
            f"peer-{index}": LocalAgentConfig(
                data_dir=Path("agent_data") / f"peer-{index}",
                port=8801 + index,
            )
            for index in range(11)
        }
        roster = MultiAgentConfig(agents=configs)
        for name, config in configs.items():
            peer_root = config.resolve_data_dir(project_dir)
            peer_root.mkdir(parents=True, exist_ok=True)
            (peer_root / "kestrel_prime.db").touch()
            (peer_root / f"{name}_did.json").write_text("{}", encoding="utf-8")

        documents = [
            {
                "id": f"did:web:example.test:peer-{index}",
                "verificationMethod": [
                    {
                        "id": f"did:web:example.test:peer-{index}#key-1",
                        "controller": f"did:web:example.test:peer-{index}",
                        "publicKeyMultibase": "z" + ("K" * 3_000),
                    }
                ],
            }
            for index in range(11)
        ]
        anchors = iter(document["id"] for document in documents)
        mock_process = MagicMock(pid=12345)
        consumed_paths = []

        def windows_constrained_popen(*args, **kwargs):
            assert max(len(value) for value in kwargs["env"].values()) <= 32_767
            assert A2A_PEER_IDENTITY_DOCUMENTS_ENV not in kwargs["env"]
            registry_path = Path(
                kwargs["env"][A2A_PEER_IDENTITY_DOCUMENTS_FILE_ENV]
            )
            assert len(
                kwargs["env"][A2A_PEER_IDENTITY_DOCUMENTS_SHA256_ENV]
            ) == 64
            assert registry_path.is_file()
            recipient = MagicMock(a2a_did_resolver=None)
            resolver = install_process_a2a_did_resolver(
                recipient,
                environment=kwargs["env"],
            )
            assert resolver is not None
            assert resolver.resolve(documents[-1]["id"]) == documents[-1]
            assert not registry_path.exists()
            consumed_paths.append(registry_path)
            return mock_process

        with (
            patch(
                "kestrel_sovereign.identity.local_anchor.read_anchor_agent_did_sync",
                side_effect=anchors,
            ),
            patch(
                "kestrel_sovereign.multi_agent.process_manager."
                "launcher_attested_a2a_verification_document",
                side_effect=documents,
            ),
            patch(
                "kestrel_sovereign.a2a.did_registry."
                "_platform_requires_process_registry_file",
                return_value=True,
            ),
            patch("subprocess.Popen", side_effect=windows_constrained_popen),
        ):
            started = pm.start_agent("peer-0", configs["peer-0"], roster=roster)

        assert started.pid == 12345
        assert len(consumed_paths) == 1

    def test_failed_launch_removes_staged_peer_registry(
        self,
        pm,
        project_dir,
    ):
        """A failed Popen must not strand its one-shot registry handoff."""

        cfg = LocalAgentConfig(data_dir=Path("agent_data/claw"), port=8801)
        staged_paths = []

        def failed_popen(*args, **kwargs):
            staged_paths.append(
                Path(kwargs["env"][A2A_PEER_IDENTITY_DOCUMENTS_FILE_ENV])
            )
            assert staged_paths[-1].is_file()
            raise OSError("simulated Windows launch failure")

        with (
            patch(
                "kestrel_sovereign.a2a.did_registry."
                "_platform_requires_process_registry_file",
                return_value=True,
            ),
            patch("subprocess.Popen", side_effect=failed_popen),
            pytest.raises(OSError, match="simulated Windows launch failure"),
        ):
            pm.start_agent("claw", cfg)

        assert len(staged_paths) == 1
        assert not staged_paths[0].exists()

    def test_two_children_do_not_inherit_one_shared_parent_export_root(
        self,
        pm,
        project_dir,
    ):
        configs = {
            "claw": LocalAgentConfig(
                data_dir=Path("agent_data/claw"),
                port=8801,
            ),
            "testbot": LocalAgentConfig(
                data_dir=Path("agent_data/testbot"),
                port=8802,
            ),
        }
        processes = [MagicMock(pid=12345), MagicMock(pid=12346)]

        with (
            patch.object(
                pm,
                "_load_env",
                return_value={"KESTREL_DATA_DIR": "/shared-parent-root"},
            ),
            patch("subprocess.Popen", side_effect=processes) as mock_popen,
        ):
            for name, config in configs.items():
                pm.start_agent(name, config)

        export_roots = [
            call.kwargs["env"]["KESTREL_IDENTITY_EXPORT_DIR"]
            for call in mock_popen.call_args_list
        ]
        assert export_roots == [
            str((project_dir / "agent_data" / name).resolve())
            for name in configs
        ]
        assert len(set(export_roots)) == 2
        assert {
            call.kwargs["env"]["KESTREL_DATA_DIR"]
            for call in mock_popen.call_args_list
        } == {"/shared-parent-root"}

    def test_start_agent_port_in_use_raises(self, pm, project_dir):
        """Start raises RuntimeError if port is already in use."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )

        with patch.object(ProcessManager, "is_port_in_use", return_value=True):
            with pytest.raises(RuntimeError, match="port 8801 already in use"):
                pm.start_agent("claw", cfg)

    def test_start_agent_validation_failure_raises(self, pm, project_dir):
        """Start raises RuntimeError if data_dir validation fails."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/nonexistent"), port=8803,
        )

        with pytest.raises(RuntimeError, match="validation failed"):
            pm.start_agent("bad", cfg)

    def test_start_agent_already_running_returns_existing(self, pm, project_dir):
        """Start returns existing AgentProcess if already running."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )

        # Pre-write a PID file with our own PID (running)
        agent_dir = (project_dir / "agent_data" / "claw").resolve()
        pid_file = ProcessManager.agent_pid_file(agent_dir)
        ProcessManager.write_pid(pid_file, os.getpid())

        # Should not spawn a new process
        with patch("subprocess.Popen") as mock_popen:
            ap = pm.start_agent("claw", cfg)

        mock_popen.assert_not_called()
        assert ap.pid == os.getpid()

    def test_start_agent_writes_pid_file(self, pm, project_dir):
        """Start writes PID to the agent's pid file."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )

        mock_process = MagicMock()
        mock_process.pid = 54321

        with patch("subprocess.Popen", return_value=mock_process):
            pm.start_agent("claw", cfg)

        agent_dir = (project_dir / "agent_data" / "claw").resolve()
        pid_file = ProcessManager.agent_pid_file(agent_dir)
        # The recorded PID, read straight off the file: 54321 is a mock and
        # names no process, so ``read_pid`` correctly withholds it.
        record = ProcessManager.read_pid_record(pid_file)
        assert record.pid == 54321
        # The identity that makes the record verifiable is recorded with it.
        payload = json.loads(pid_file.read_text())
        assert payload["pid"] == 54321
        assert payload["root"] == str(pm.project_dir)
        assert payload["port"] == cfg.port


# -----------------------------------------------------------------------
# Governing-constitution source handoff (#2553)
# -----------------------------------------------------------------------

class TestConstitutionSourceDescriptorHandoff:
    """A subprocess child must audit the source the in-process host would.

    The child starts with multi_agent.toml loading disabled and cannot receive
    ``KestrelAgent`` constructor arguments, so a per-agent descriptor that is
    not carried in its environment leaves it auditing the packaged
    constitution while doctor and reanchor resolve the descriptor's source.
    """

    EXTERNAL_TEXT = b"# Operator constitution\n\nBe kind.\n"

    @pytest.fixture(autouse=True)
    def _no_ambient_source(self, monkeypatch):
        from kestrel_sovereign.constitution.source_descriptor import (
            CONSTITUTION_SOURCE_DESCRIPTOR_ENV,
        )
        from kestrel_sovereign.constitution.trust_root import (
            SOVEREIGN_TRUST_ROOT_ENV,
        )

        monkeypatch.delenv(CONSTITUTION_SOURCE_DESCRIPTOR_ENV, raising=False)
        monkeypatch.delenv(SOVEREIGN_TRUST_ROOT_ENV, raising=False)

    @pytest.fixture
    def signed_source(self, tmp_path):
        """A real external source, a descriptor for it, and the trust root."""
        import hashlib

        from kestrel_sovereign.constitution.amendment_artifact import (
            did_document_from_legacy_public_key,
        )
        from kestrel_sovereign.constitution.source_descriptor import (
            build_legacy_signed_source_descriptor,
        )
        from kestrel_sovereign.security.crypto_suite import Secp256k1Suite

        keypair = Secp256k1Suite().generate_keypair()
        root_did = "did:pkh:eip155:1:0x0000000000000000000000000000000000002553"
        operator = tmp_path / "operator"
        operator.mkdir()
        trust_root = operator / "sovereign-root.did.json"
        trust_root.write_text(
            json.dumps(did_document_from_legacy_public_key(root_did, keypair.public_key)),
            encoding="utf-8",
        )
        source = operator / "CUSTOM_CONSTITUTION.md"
        source.write_bytes(self.EXTERNAL_TEXT)

        def write_descriptor(name: str) -> Path:
            descriptor = build_legacy_signed_source_descriptor(
                signer_did=root_did,
                source_kind="external",
                source_path=str(source),
                content_sha256=hashlib.sha256(self.EXTERNAL_TEXT).hexdigest(),
                private_key=keypair.private_key,
            )
            path = operator / name
            path.write_text(json.dumps(descriptor), encoding="utf-8")
            return path

        return SimpleNamespace(
            source=source,
            trust_root=trust_root,
            descriptor=write_descriptor("source.signed.json"),
            other_descriptor=write_descriptor("other.signed.json"),
        )

    @staticmethod
    def _launch(pm, cfg):
        with patch("subprocess.Popen", return_value=MagicMock(pid=12345)) as popen:
            pm.start_agent("claw", cfg)
        return popen.call_args.kwargs["env"]

    def test_the_child_audits_the_agents_descriptor_source(
        self, pm, project_dir, signed_source
    ):
        from kestrel_sovereign.constitution.resolver import (
            resolve_governing_source,
        )
        from kestrel_sovereign.constitution.source_descriptor import (
            CONSTITUTION_SOURCE_DESCRIPTOR_ENV,
        )
        from kestrel_sovereign.paths import spawned_agent_env

        (project_dir / ".env").write_text(
            f"KESTREL_SOVEREIGN_TRUST_ROOT_PATH={signed_source.trust_root}\n",
            encoding="utf-8",
        )
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"),
            port=8801,
            constitution_source_descriptor=signed_source.descriptor,
        )

        child_env = self._launch(pm, cfg)

        assert child_env[CONSTITUTION_SOURCE_DESCRIPTOR_ENV] == str(
            signed_source.descriptor.resolve()
        )
        # The child's KestrelAgent has no explicit descriptor: it resolves
        # from its environment alone. That must equal the in-process host's
        # and doctor's view (explicit per-agent path over the launch env).
        child_view = resolve_governing_source(environ=child_env)
        host_view = resolve_governing_source(
            descriptor_path=cfg.constitution_source_descriptor,
            environ=spawned_agent_env(project_dir),
        )
        assert child_view.kind == host_view.kind == "external"
        assert child_view.path == host_view.path == str(signed_source.source)

    def test_a_project_env_descriptor_reaches_the_child(
        self, pm, project_dir, signed_source
    ):
        from kestrel_sovereign.constitution.source_descriptor import (
            CONSTITUTION_SOURCE_DESCRIPTOR_ENV,
        )

        (project_dir / ".env").write_text(
            f"{CONSTITUTION_SOURCE_DESCRIPTOR_ENV}={signed_source.descriptor}\n",
            encoding="utf-8",
        )
        cfg = LocalAgentConfig(data_dir=Path("agent_data/claw"), port=8801)

        child_env = self._launch(pm, cfg)

        assert child_env[CONSTITUTION_SOURCE_DESCRIPTOR_ENV] == str(
            signed_source.descriptor.resolve()
        )

    def test_no_descriptor_leaves_the_child_an_explicit_blank(self, pm):
        """Blank, not absent: a child-side ``.env`` load without override
        must not be able to supply a descriptor the launcher did not."""
        from kestrel_sovereign.constitution.source_descriptor import (
            CONSTITUTION_SOURCE_DESCRIPTOR_ENV,
        )

        cfg = LocalAgentConfig(data_dir=Path("agent_data/claw"), port=8801)

        assert self._launch(pm, cfg)[CONSTITUTION_SOURCE_DESCRIPTOR_ENV] == ""

    @pytest.mark.parametrize("where", ["project_env", "process_env"])
    def test_a_conflicting_descriptor_refuses_the_launch(
        self, pm, project_dir, signed_source, monkeypatch, where
    ):
        """The conflict the in-process agent would see must not be erased by
        pinning one side of it into the child's environment."""
        from kestrel_sovereign.constitution.source_descriptor import (
            CONSTITUTION_SOURCE_DESCRIPTOR_ENV,
        )

        if where == "project_env":
            (project_dir / ".env").write_text(
                f"{CONSTITUTION_SOURCE_DESCRIPTOR_ENV}="
                f"{signed_source.other_descriptor}\n",
                encoding="utf-8",
            )
        else:
            monkeypatch.setenv(
                CONSTITUTION_SOURCE_DESCRIPTOR_ENV,
                str(signed_source.other_descriptor),
            )
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"),
            port=8801,
            constitution_source_descriptor=signed_source.descriptor,
        )

        with (
            patch("subprocess.Popen") as popen,
            pytest.raises(RuntimeError, match="Ambiguous"),
        ):
            pm.start_agent("claw", cfg)

        popen.assert_not_called()

    def test_the_offline_shell_agent_gets_the_agents_descriptor(
        self, project_dir, signed_source, monkeypatch
    ):
        """``kestrel shell``'s in-process fallback builds a KestrelAgent for a
        named multi-agent entry; without the descriptor it audits the package."""
        import asyncio

        import kestrel_sovereign.cli as cli_module

        config = LocalAgentConfig(
            data_dir="agent_data/claw",
            port=8801,
            constitution_source_descriptor=signed_source.descriptor,
        )
        roster = MultiAgentConfig(agents={"claw": config})
        forwarded = {}

        async def capture_shell(_agent_dir, _args, **kwargs):
            forwarded.update(kwargs)
            return 0

        with (
            patch.object(cli_module, "_get_project_dir", return_value=project_dir),
            patch.object(cli_module, "load_project_env"),
            patch.object(cli_module.MultiAgentConfig, "load", return_value=roster),
            patch.object(
                cli_module, "_detect_running_agent_server", return_value=None
            ),
            patch.object(cli_module, "_run_shell", side_effect=capture_shell),
        ):
            assert cli_module.cmd_shell(SimpleNamespace(name="claw", app=None)) == 0

        assert forwarded["constitution_source_descriptor"] == signed_source.descriptor

        class _Constructed(Exception):
            pass

        constructed = {}

        def capture_agent(**kwargs):
            constructed.update(kwargs)
            raise _Constructed

        storage = MagicMock()
        storage.initialize = AsyncMock()
        storage.close = AsyncMock()
        storage.get_nodes_by_type = AsyncMock(
            return_value=[SimpleNamespace(node_id="did:test:claw")]
        )
        monkeypatch.setattr(
            "kestrel_sovereign.storage.AsyncStorage", lambda _path: storage
        )
        monkeypatch.setattr(
            "kestrel_sovereign.kestrel_agent.KestrelAgent", capture_agent
        )
        monkeypatch.setattr(
            "kestrel_sovereign.llm.service.LLMService", lambda: object()
        )

        with pytest.raises(_Constructed):
            asyncio.run(
                cli_module._run_shell(
                    project_dir,
                    SimpleNamespace(app=None),
                    constitution_source_descriptor=signed_source.descriptor,
                )
            )

        assert constructed["constitution_source_descriptor_path"] == (
            signed_source.descriptor
        )

    def test_a_missing_descriptor_refuses_the_launch(self, pm, tmp_path):
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"),
            port=8801,
            constitution_source_descriptor=tmp_path / "deleted.signed.json",
        )

        with (
            patch("subprocess.Popen") as popen,
            pytest.raises(RuntimeError, match="never falls back"),
        ):
            pm.start_agent("claw", cfg)

        popen.assert_not_called()


# -----------------------------------------------------------------------
# Terminate agent tests
# -----------------------------------------------------------------------

class TestTerminateAgent:
    """Test terminating agent processes."""

    def test_terminate_unregistered_agent_returns_true(self, pm):
        """Terminating an unregistered agent is a no-op (returns True)."""
        assert pm.terminate_agent("nonexistent") is True

    def test_terminate_agent_not_running_returns_true(self, pm, project_dir):
        """Terminating a registered but non-running agent returns True."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        pm.register_agent("claw", cfg)
        assert pm.terminate_agent("claw") is True

    def test_terminate_agent_sends_sigterm(self, pm, project_dir):
        """Terminating a running agent sends SIGTERM first."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        ap = pm.register_agent("claw", cfg)
        ap.pid = 99999  # Fake running PID

        # Call sequence: (1) initial check → True, (2) graceful-wait loop → False
        # (break), (3) force-kill check → False (skip), (4) the post-stop
        # verification that decides the return value → False (confirmed gone).
        with patch.object(ProcessManager, "is_process_running",
                          side_effect=[True, False, False, False]), \
             patch.object(ProcessManager, "kill_process") as mock_kill, \
             patch("time.sleep"):
            pm.terminate_agent("claw")

        # The identity is carried into the signal so a PID that changed
        # hands since registration is not signalled (#2995).
        mock_kill.assert_called_once_with(99999, force=False, started_at=None)

    def test_terminate_agent_escalates_to_sigkill(self, pm, project_dir):
        """If agent doesn't stop gracefully, SIGKILL is sent."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        ap = pm.register_agent("claw", cfg)
        ap.pid = 99999

        # Process always reports as running (ignores SIGTERM)
        with patch.object(ProcessManager, "is_process_running", return_value=True), \
             patch.object(ProcessManager, "kill_process") as mock_kill, \
             patch("time.sleep"):
            pm.terminate_agent("claw", timeout=0.01)

        # Should have been called at least twice: SIGTERM then SIGKILL
        assert mock_kill.call_count >= 2
        # First call: graceful (force=False)
        first_call = mock_kill.call_args_list[0]
        assert first_call == ((99999,), {"force": False, "started_at": None})
        # Last call: forced (force=True)
        last_call = mock_kill.call_args_list[-1]
        assert last_call == ((99999,), {"force": True, "started_at": None})

    def test_terminate_agent_clears_pid(self, pm, project_dir):
        """Terminating an agent clears its PID file."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        ap = pm.register_agent("claw", cfg)
        ap.pid = 99999

        # Write PID file
        ProcessManager.write_pid(ap.pid_file, 99999)

        with patch.object(ProcessManager, "is_process_running", return_value=False):
            pm.terminate_agent("claw")

        assert not ap.pid_file.exists()

    def test_terminate_agent_that_survives_sigkill_reports_failure(self, pm, project_dir):
        """An agent still running after SIGKILL must not be reported stopped."""
        cfg = LocalAgentConfig(data_dir=Path("agent_data/claw"), port=8801)
        ap = pm.register_agent("claw", cfg)
        ap.pid = 99999
        ProcessManager.write_pid(ap.pid_file, 99999)

        # The process ignores every signal it is sent.
        with patch.object(ProcessManager, "is_process_running", return_value=True), \
             patch.object(ProcessManager, "kill_process"), \
             patch("time.sleep"):
            result = pm.terminate_agent("claw", timeout=0.01)

        assert result is False
        # The PID file is the only record of a process that outlived termination;
        # clearing it would strand a live agent with nothing pointing at it.
        assert ap.pid_file.exists()
        assert ap.pid == 99999
        assert ap.stop_failure == "is still running after SIGKILL"

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="the start-time refusal is checked against a real POSIX child",
    )
    def test_a_refused_stop_signal_is_reported_without_waiting(self, pm, project_dir):
        """A signal that never reached the agent started no shutdown (#3781).

        Waiting out the stop deadline for it turned a refusal into a minute's
        delay per agent before the same failure was reported. The refusal is
        the real one: the recorded start time does not match the live process
        holding the number, so ``kill_process`` withholds both signals.
        """
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(300)"]
        )
        try:
            live_start = ProcessManager.process_start_time(child.pid)
            assert live_start is not None
            ap = pm.register_agent("claw", LocalAgentConfig(
                data_dir=Path("agent_data/claw"), port=8801,
            ))
            ap.pid = child.pid
            # Recorded long before the live process began: its number was reused.
            ap.started_at = live_start - 3600
            ProcessManager.write_pid(ap.pid_file, child.pid)

            with patch.object(ProcessManager, "wait_for_exit") as wait:
                result = pm.terminate_agent("claw")
            still_alive = child.poll() is None
        finally:
            child.kill()
            child.wait()

        assert result is False
        wait.assert_not_called()
        assert still_alive, "a process the stop could not identify was signalled"
        assert ap.stop_failure == "could not be signalled and is still running"
        assert ap.pid_file.exists()
        assert ap.pid == child.pid

    def test_a_refused_signal_to_an_agent_that_already_exited_is_a_stop(
        self, pm, project_dir
    ):
        """The agent exited between the liveness check and the signal."""
        ap = pm.register_agent("claw", LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        ))
        ap.pid = 99999
        ProcessManager.write_pid(ap.pid_file, 99999)

        with patch.object(ProcessManager, "is_process_running",
                          side_effect=[True, False]), \
             patch.object(ProcessManager, "kill_process", return_value=False), \
             patch.object(ProcessManager, "wait_for_exit") as wait:
            result = pm.terminate_agent("claw")

        assert result is True
        wait.assert_not_called()
        assert not ap.pid_file.exists()
        assert ap.pid is None
        assert ap.stop_failure is None

    def test_terminate_all_names_the_agents_that_survived(self, pm, project_dir):
        """terminate_all reports which agents outlived it rather than dropping it."""
        for name, port in (("claw", 8801), ("testbot", 8802)):
            ap = pm.register_agent(name, LocalAgentConfig(
                data_dir=Path(f"agent_data/{name}"), port=port,
            ))
            ap.pid = 99999 if name == "claw" else 99998

        # 'claw' ignores signals; 'testbot' dies on the first check.
        def _running(pid):
            return pid == 99999

        with patch.object(ProcessManager, "is_process_running", side_effect=_running), \
             patch.object(ProcessManager, "kill_process"), \
             patch("time.sleep"):
            survivors = pm.terminate_all(timeout=0.01)

        assert survivors == ["claw"]

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="zombies are a POSIX process state; Windows leaves none to reap",
    )
    def test_a_zombie_child_counts_as_stopped_and_is_reaped(self, pm, project_dir):
        """A killed child this process parented is a zombie until waited on.

        It has already exited, holds no port and can never run again, yet the
        raw ``os.kill(pid, 0)`` syscall still succeeds for it. Treating that as
        liveness made a perfectly successful stop report failure — and keep
        reporting it until the parent exited. ``start_agent`` uses
        ``subprocess.Popen``, so this process really is the parent; a real
        zombie is used because a mocked probe cannot exhibit what is being
        fixed.

        Two layers are asserted, because each covers the other's gap: the
        probe rejects zombie status (which also covers children this process
        did not parent, e.g. under a non-reaping container PID 1), and the
        stop reaps its own children so they do not accumulate.
        """
        import subprocess
        import sys as _sys

        child = subprocess.Popen(
            [_sys.executable, "-c", "import time; time.sleep(300)"]
        )
        child.kill()
        time.sleep(0.5)
        # Deliberately not reaped here — that is the condition under test.

        def _raw_syscall_says_alive() -> bool:
            try:
                os.kill(child.pid, 0)
                return True
            except OSError:
                return False

        assert _raw_syscall_says_alive(), "setup must produce an unreaped zombie"
        assert ProcessManager.is_process_running(child.pid) is False, (
            "the liveness probe must not count a zombie as running"
        )

        cfg = LocalAgentConfig(data_dir=Path("agent_data/claw"), port=8801)
        ap = pm.register_agent("claw", cfg)
        ap.pid = child.pid
        ProcessManager.write_pid(ap.pid_file, child.pid)

        try:
            result = pm.terminate_agent("claw", timeout=0.01)
            # Observed BEFORE the cleanup below. Waiting first would reap the
            # child itself and the assertion would be checking this test's own
            # housekeeping rather than the stop's.
            reaped_by_stop = not _raw_syscall_says_alive()
        finally:
            try:
                child.wait(timeout=5)
            except Exception:
                pass

        assert result is True
        assert not ap.pid_file.exists()
        assert reaped_by_stop, (
            "the stop left its own child unreaped; zombies accumulate for the "
            "lifetime of the parent"
        )


# -----------------------------------------------------------------------
# Start/stop all tests
# -----------------------------------------------------------------------

class TestStartStopAll:
    """Test bulk start/stop operations."""

    def test_start_autostart_agents(self, pm, project_dir, multi_agent_config):
        """start_autostart_agents starts only autostart=True agents."""
        mock_process = MagicMock()
        mock_process.pid = 11111

        with patch("subprocess.Popen", return_value=mock_process):
            started = pm.start_autostart_agents(multi_agent_config)

        # Only "claw" has autostart=True
        assert "claw" in started
        assert "testbot" not in started

    def test_start_autostart_agents_passes_the_active_roster(self, pm, multi_agent_config):
        """Programmatic rosters remain the one source for child trust registries."""

        started_process = AgentProcess(
            name="claw",
            port=8801,
            data_dir=Path("/tmp/claw"),
            pid=12345,
        )
        with patch.object(
            pm,
            "start_agent",
            return_value=started_process,
        ) as start_agent:
            pm.start_autostart_agents(multi_agent_config)

        assert start_agent.call_args.kwargs["roster"] is multi_agent_config

    def test_start_autostart_handles_errors(self, pm, project_dir):
        """start_autostart_agents logs errors but continues."""
        config = MultiAgentConfig(
            agents={
                "bad": LocalAgentConfig(
                    data_dir=Path("agent_data/nonexistent"), port=9901, autostart=True,
                ),
                "claw": LocalAgentConfig(
                    data_dir=Path("agent_data/claw"), port=8801, autostart=True,
                ),
            }
        )

        mock_process = MagicMock()
        mock_process.pid = 22222

        with patch("subprocess.Popen", return_value=mock_process):
            started = pm.start_autostart_agents(config)

        # "bad" fails validation, "claw" succeeds
        assert "bad" not in started
        assert "claw" in started

    def test_terminate_all(self, pm, project_dir):
        """terminate_all terminates all registered agent processes."""
        cfg1 = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        cfg2 = LocalAgentConfig(
            data_dir=Path("agent_data/testbot"), port=8802,
        )
        pm.register_agent("claw", cfg1)
        pm.register_agent("testbot", cfg2)

        with patch.object(pm, "terminate_agent") as mock_stop:
            pm.terminate_all()

        assert mock_stop.call_count == 2


# -----------------------------------------------------------------------
# Status tests
# -----------------------------------------------------------------------

class TestAgentStatus:
    """Test status reporting."""

    def test_status_unknown_agent(self, pm):
        """Unknown agent returns status='unknown'."""
        result = pm.get_agent_status("nonexistent")
        assert result["status"] == "unknown"

    def test_status_stopped_agent(self, pm, project_dir):
        """Registered but not running agent returns status='stopped'."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        pm.register_agent("claw", cfg)

        result = pm.get_agent_status("claw")
        assert result["status"] == "stopped"
        assert result["pid"] is None
        assert result["port"] == 8801

    def test_status_running_agent(self, pm, project_dir):
        """Running agent returns status='running' with PID."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        ap = pm.register_agent("claw", cfg)
        ap.pid = os.getpid()  # Use our PID so it appears running

        result = pm.get_agent_status("claw")
        assert result["status"] == "running"
        assert result["pid"] == os.getpid()

    def test_get_all_status(self, pm, project_dir):
        """get_all_status returns status for all registered agents."""
        cfg1 = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        cfg2 = LocalAgentConfig(
            data_dir=Path("agent_data/testbot"), port=8802,
        )
        pm.register_agent("claw", cfg1)
        pm.register_agent("testbot", cfg2)

        result = pm.get_all_status()
        assert "claw" in result
        assert "testbot" in result
        assert result["claw"]["port"] == 8801
        assert result["testbot"]["port"] == 8802


# -----------------------------------------------------------------------
# Log reading tests
# -----------------------------------------------------------------------

class TestReadLogs:
    """Test log file reading."""

    def test_read_logs_no_agent(self, pm):
        """read_logs for unknown agent returns None."""
        assert pm.read_logs("nonexistent") is None

    def test_read_logs_no_file(self, pm, project_dir):
        """read_logs returns None when log file doesn't exist."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        pm.register_agent("claw", cfg)
        assert pm.read_logs("claw") is None

    def test_read_logs_with_content(self, pm, project_dir):
        """read_logs returns last N lines of log file."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        ap = pm.register_agent("claw", cfg)

        # Write some log lines
        log_lines = [f"log line {i}" for i in range(100)]
        ap.log_file.write_text("\n".join(log_lines))

        result = pm.read_logs("claw", lines=10)
        lines = result.split("\n")
        assert len(lines) == 10
        assert "log line 99" in lines[-1]

    def test_read_logs_fewer_than_requested(self, pm, project_dir):
        """read_logs returns all lines when file has fewer than requested."""
        cfg = LocalAgentConfig(
            data_dir=Path("agent_data/claw"), port=8801,
        )
        ap = pm.register_agent("claw", cfg)

        ap.log_file.write_text("line 1\nline 2\nline 3")

        result = pm.read_logs("claw", lines=100)
        assert result.count("\n") == 2  # 3 lines, 2 newlines


# -----------------------------------------------------------------------
# AgentProcess dataclass tests
# -----------------------------------------------------------------------

class TestAgentProcess:
    """Test AgentProcess dataclass."""

    def test_defaults(self):
        """AgentProcess has sensible defaults."""
        ap = AgentProcess(name="test", port=8801, data_dir=Path("/tmp/test"))
        assert ap.pid is None
        assert ap.pid_file is None
        assert ap.log_file is None

    def test_all_fields(self, tmp_path):
        """AgentProcess stores all fields."""
        ap = AgentProcess(
            name="claw",
            port=8801,
            data_dir=tmp_path,
            pid=12345,
            pid_file=tmp_path / "agent.pid",
            log_file=tmp_path / "agent.log",
        )
        assert ap.name == "claw"
        assert ap.port == 8801
        assert ap.pid == 12345


# -----------------------------------------------------------------------
# Stdout pump (issue #812 — agent subprocess output → host stdout)
# -----------------------------------------------------------------------


class TestPumpStdout:
    """Verify the tee daemon thread mirrors subprocess output to file + stdout."""

    def test_pump_writes_to_log_and_stdout(self, tmp_path, capfd):
        """A real ``echo`` subprocess: every output line lands in the log file
        AND in the parent's stdout (prefixed)."""
        import subprocess
        import sys
        log_file = tmp_path / "agent.log"
        marker = "PUMP_TEST_MARKER_42"
        with subprocess.Popen(
            [sys.executable, "-c", f"print('{marker}'); print('second-line')"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            bufsize=1,
        ) as process:
            # The caller owns the pipe; the pump only borrows it.
            ProcessManager._pump_stdout(process, log_file, "[agent:test] ")
            process.wait(timeout=5)

        # File contains both lines verbatim
        log_text = log_file.read_text(encoding="utf-8")
        assert marker in log_text
        assert "second-line" in log_text

        # Parent stdout (captured by capfd) shows both lines, prefixed
        captured = capfd.readouterr()
        assert f"[agent:test] {marker}" in captured.out
        assert "[agent:test] second-line" in captured.out

    def test_pump_survives_log_write_failure(self, tmp_path, capfd):
        """If the log file path can't be opened, the pump warns and exits;
        it doesn't propagate the exception (which would silently kill the
        background thread for all future output)."""
        import subprocess
        import sys
        log_file = tmp_path / "does" / "not" / "exist" / "agent.log"  # parent dirs missing
        with subprocess.Popen(
            [sys.executable, "-c", "print('payload')"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        ) as process:
            # Even when the pump cannot open its sink, this caller must close
            # its original pipe after the real child finishes.
            ProcessManager._pump_stdout(process, log_file, "[agent:bad] ")
            process.wait(timeout=5)


class TestSpawnUnbuffered:
    """``ProcessManager._spawn`` must force ``PYTHONUNBUFFERED=1`` in the
    child env so the parent's pump thread sees runtime log lines
    immediately. Without this, the host's Python child detects its
    stdout is a pipe (not a TTY) and switches to block-buffered
    mode (~4 KiB), which holds sparse runtime WARN/ERROR lines until
    the buffer fills — on a long-running uvicorn that buffer never
    fills, so host.log appears to "freeze" after the chatty startup
    and runtime errors silently vanish. This is the root cause of
    the observability blackout that hid Emma's memory_feature
    failures."""

    def test_spawn_sets_pythonunbuffered_when_unset(self, pm, tmp_path):
        """The default env passed to _spawn has no PYTHONUNBUFFERED.
        The spawn helper must inject it so the child Python is
        line-flush instead of 4KiB-block-flush."""
        import subprocess
        captured = {}

        class _FakeProcess:
            pid = 12345
            stdout = None

            def wait(self, timeout=None):
                return 0

        def _fake_popen(cmd, **kwargs):
            captured["env"] = kwargs.get("env")
            return _FakeProcess()

        with patch.object(subprocess, "Popen", side_effect=_fake_popen):
            # Also patch the pump thread so we don't try to read from None.
            with patch("threading.Thread"):
                pm._spawn(
                    cmd=["python", "-c", "pass"],
                    env={"PATH": "/usr/bin"},  # NO PYTHONUNBUFFERED set
                    log_file=tmp_path / "spawn.log",
                    pid_file=tmp_path / "spawn.pid",
                    agent_name="probe",
                )

        env = captured["env"]
        assert env is not None
        assert env.get("PYTHONUNBUFFERED") == "1", (
            f"_spawn must force PYTHONUNBUFFERED=1 in the child env. "
            f"Without it, runtime log lines block-buffer in the child's "
            f"stdout and never reach host.log after the startup phase. "
            f"Got PYTHONUNBUFFERED={env.get('PYTHONUNBUFFERED')!r}."
        )

    def test_spawn_does_not_mutate_caller_env(self, pm, tmp_path):
        """The caller's env dict must not gain a PYTHONUNBUFFERED key
        as a side effect — that would surprise callers passing their
        own carefully-curated env (e.g. integration tests, CI pipes
        verifying buffered behavior). The spawn helper must copy."""
        import subprocess

        class _FakeProcess:
            pid = 12345
            stdout = None

            def wait(self, timeout=None):
                return 0

        caller_env = {"PATH": "/usr/bin"}
        with patch.object(subprocess, "Popen", return_value=_FakeProcess()):
            with patch("threading.Thread"):
                pm._spawn(
                    cmd=["python", "-c", "pass"],
                    env=caller_env,
                    log_file=tmp_path / "spawn.log",
                    pid_file=tmp_path / "spawn.pid",
                )

        assert "PYTHONUNBUFFERED" not in caller_env, (
            "_spawn must copy the caller's env before mutating; "
            "mutating in place would leak the override back into a "
            "shared dict held by tests or higher-level config code."
        )

    def test_spawn_respects_caller_pythonunbuffered_override(self, pm, tmp_path):
        """If the caller explicitly sets PYTHONUNBUFFERED themselves
        (e.g. PYTHONUNBUFFERED=0 to debug buffer behavior), don't
        overwrite it. ``setdefault`` semantics preserve caller intent."""
        import subprocess
        captured = {}

        class _FakeProcess:
            pid = 12345
            stdout = None

            def wait(self, timeout=None):
                return 0

        def _fake_popen(cmd, **kwargs):
            captured["env"] = kwargs.get("env")
            return _FakeProcess()

        with patch.object(subprocess, "Popen", side_effect=_fake_popen):
            with patch("threading.Thread"):
                pm._spawn(
                    cmd=["python", "-c", "pass"],
                    env={"PATH": "/usr/bin", "PYTHONUNBUFFERED": "0"},
                    log_file=tmp_path / "spawn.log",
                    pid_file=tmp_path / "spawn.pid",
                )

        assert captured["env"]["PYTHONUNBUFFERED"] == "0", (
            "An explicit caller override must survive — _spawn uses "
            "setdefault, not assignment."
        )


class TestSpawnDetached:
    """``_spawn_detached`` hands the log file's fd straight to the
    child via Popen ``stdout=fd, stderr=STDOUT``, then closes the
    parent's reference. The child inherits the duplicated fd and
    keeps writing to the file even after the launcher exits — which
    is exactly what ``kestrel start`` needs since it's fire-and-exit.

    The existing ``_spawn`` (pipe+pump) writes are LOST after the
    launcher exits because the daemon pump thread dies with its
    parent and the child's stdout pipe gets EPIPE on subsequent
    writes. This bug hid runtime errors after every restart."""

    @pytest.mark.parametrize("failure", [None, "create", "convert", "inherit"])
    def test_windows_native_append_handle_ownership(self, tmp_path, monkeypatch, failure):
        """Append rights survive Popen's handle transfer; failed handoffs close."""
        import ctypes
        import os
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        from kestrel_sovereign.multi_agent.process_manager import _open_detached_log

        kernel = SimpleNamespace(CreateFileW=Mock(return_value=987), CloseHandle=Mock())
        converter = Mock(return_value=456)
        inheritable = Mock()
        close = Mock()
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
        monkeypatch.setattr(ctypes, "get_last_error", Mock(return_value=5), raising=False)
        monkeypatch.setattr(ctypes, "WinError", lambda _error: OSError("create denied"), raising=False)
        monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(open_osfhandle=converter))
        monkeypatch.setattr(os, "O_BINARY", 0x8000, raising=False)
        monkeypatch.setattr(os, "set_inheritable", inheritable)
        monkeypatch.setattr(os, "close", close)
        if failure == "create":
            kernel.CreateFileW.return_value = ctypes.c_void_p(-1).value
        elif failure == "convert":
            converter.side_effect = OSError("convert denied")
        elif failure == "inherit":
            inheritable.side_effect = OSError("inherit denied")

        if failure is None:
            assert _open_detached_log(tmp_path / "append.log") == 456
        else:
            with pytest.raises(OSError):
                _open_detached_log(tmp_path / "append.log")
        args = kernel.CreateFileW.call_args.args
        assert args[1] == 0x0004 | 0x00100000  # no FILE_WRITE_DATA/GENERIC_WRITE
        assert args[2:6] == (7, None, 4, 0x80)  # sharing, no inherit, OPEN_ALWAYS
        if failure == "create":
            converter.assert_not_called()
        else:
            converter.assert_called_once_with(987, os.O_WRONLY | os.O_BINARY)
        if failure == "convert":
            kernel.CloseHandle.assert_called_once_with(987)
        else:
            kernel.CloseHandle.assert_not_called()
        if failure == "inherit":
            close.assert_called_once_with(456)
        else:
            close.assert_not_called()
        if failure not in {"create", "convert"}:
            inheritable.assert_called_once_with(456, False)

    def test_detached_failed_spawn_closes_parent_log_fd(self, pm, tmp_path):
        import os

        captured = []
        def refuse_spawn(_cmd, **kwargs):
            captured.append(kwargs["stdout"])
            raise OSError("spawn refused")
        with patch("subprocess.Popen", side_effect=refuse_spawn):
            with pytest.raises(OSError, match="spawn refused"):
                pm._spawn_detached([], {}, tmp_path / "fail.log", tmp_path / "fail.pid")
        assert len(captured) == 1
        with pytest.raises(OSError):
            os.fstat(captured[0])
        assert not (tmp_path / "fail.pid").exists()

    def test_spawn_detached_passes_log_fd_as_stdout(self, pm, tmp_path):
        """Popen must receive an integer fd for stdout (not PIPE, not
        a file object) so the kernel handles writes directly. ``PIPE``
        was the buggy model — it requires a parent-side reader."""
        import subprocess
        captured = {}

        class _FakeProcess:
            pid = 67890
            stdout = None

            def wait(self, timeout=None):
                return 0

        def _fake_popen(cmd, **kwargs):
            captured["stdout"] = kwargs.get("stdout")
            captured["stderr"] = kwargs.get("stderr")
            captured["env"] = kwargs.get("env")
            return _FakeProcess()

        with patch.object(subprocess, "Popen", side_effect=_fake_popen):
            pm._spawn_detached(
                cmd=["python", "-c", "pass"],
                env={"PATH": "/usr/bin"},
                log_file=tmp_path / "detached.log",
                pid_file=tmp_path / "detached.pid",
            )

        # An OS file descriptor is an int.
        assert isinstance(captured["stdout"], int), (
            f"_spawn_detached must pass an int fd to Popen so the "
            f"kernel writes directly to the log file. Got "
            f"{type(captured['stdout']).__name__}={captured['stdout']!r}."
        )
        assert captured["stderr"] == subprocess.STDOUT, (
            "stderr must merge into stdout so tracebacks land in the "
            "same log file the rest of the runtime writes to."
        )
        # And PYTHONUNBUFFERED is still set (same rationale as _spawn).
        assert captured["env"]["PYTHONUNBUFFERED"] == "1"

    def test_spawn_detached_writes_to_log_file_after_parent_exits(
        self, pm, tmp_path, owned_detached_process,
    ):
        """End-to-end: spawn a real subprocess that writes a line,
        let our process method return (simulating launcher exit by
        completing the call), then verify the line is on disk.

        Before the fix, the same scenario with ``_spawn`` would race:
        the pump thread is a daemon and dies if the parent exits
        before it consumes the line. With detached fd redirection,
        the child writes the line directly — no thread needed,
        nothing to race."""
        import sys
        import time

        log_file = tmp_path / "real-detached.log"
        pid_file = tmp_path / "real-detached.pid"
        marker = "post-launcher-exit-marker-9c8b2"

        # The child writes a marker then sleeps so we can read while
        # it's still running (mimicking a long-lived uvicorn host).
        cmd = [
            sys.executable, "-c",
            f"import sys, time; "
            f"sys.stdout.write({marker!r}+'\\n'); "
            f"sys.stdout.flush(); "
            f"time.sleep(5)",
        ]
        pm._spawn_detached(
            cmd=cmd, env={"PATH": "/usr/bin"},
            log_file=log_file, pid_file=pid_file,
        )

        # Poll briefly for the marker to land. Don't sleep forever —
        # 2s is plenty for a single print to make it through the
        # kernel write path.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if log_file.exists() and marker in log_file.read_text(
                encoding="utf-8",
            ):
                break
            time.sleep(0.05)
        assert log_file.exists()
        content = log_file.read_text(encoding="utf-8")
        assert marker in content, (
            f"Detached spawn must persist child stdout to {log_file} "
            f"without a pump thread. Got content: {content!r}"
        )

    def test_spawn_detached_appends_does_not_truncate(self, pm, tmp_path):
        """Repeated launches must append to the same log file, not
        truncate. Operators rely on host.log accumulating across
        restarts so they can correlate errors across reboots."""
        import subprocess

        log_file = tmp_path / "append.log"
        log_file.write_text("PRIOR-RESTART-CONTENT\n", encoding="utf-8")

        class _FakeProcess:
            pid = 11111
            stdout = None

            def wait(self, timeout=None):
                return 0

        with patch.object(subprocess, "Popen", return_value=_FakeProcess()):
            pm._spawn_detached(
                cmd=["python", "-c", "pass"],
                env={"PATH": "/usr/bin"},
                log_file=log_file,
                pid_file=tmp_path / "append.pid",
            )

        # The file should still carry its prior content; the OS append
        # flag we opened with doesn't truncate.
        content = log_file.read_text(encoding="utf-8")
        assert "PRIOR-RESTART-CONTENT" in content, (
            "Detached spawn must open with O_APPEND so prior content "
            "(another agent's pre-restart logs) is preserved."
        )


# -----------------------------------------------------------------------
# Server command and graceful stop (#3781)
# -----------------------------------------------------------------------

_STREAMING_APP = '''
import asyncio
import os
import pathlib

MARKER = pathlib.Path(os.environ["LIFESPAN_SHUTDOWN_MARKER"])


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                MARKER.write_text("ran")
                await send({"type": "lifespan.shutdown.complete"})
                return
    # A console event stream: it never ends on its own.
    await send({
        "type": "http.response.start",
        "status": 200,
        "headers": [(b"content-type", b"text/event-stream")],
    })
    while True:
        await send({
            "type": "http.response.body",
            "body": b"data: tick\\n\\n",
            "more_body": True,
        })
        await asyncio.sleep(0.2)
'''


class TestServerCommand:
    """Every launcher serves the app through one command that can stop."""

    def test_server_command_bounds_the_graceful_shutdown(self):
        cmd = process_manager.server_command("127.0.0.1", 8801)

        assert cmd == [
            sys.executable, "-m", "uvicorn", "kestrel_sovereign.server:app",
            "--host", "127.0.0.1", "--port", "8801",
            "--timeout-graceful-shutdown",
            str(process_manager.SERVER_GRACEFUL_SHUTDOWN_SECONDS),
        ]

    def test_a_stop_waits_past_the_graceful_window(self):
        """SIGKILL inside the graceful window would skip the app's shutdown."""
        assert (
            process_manager.SERVER_TERMINATE_TIMEOUT_SECONDS
            > process_manager.SERVER_GRACEFUL_SHUTDOWN_SECONDS
        )
        assert ProcessManager.terminate_agent.__defaults__ == (
            process_manager.SERVER_TERMINATE_TIMEOUT_SECONDS,
        )

    def test_the_stop_and_the_lifespan_share_one_budget(self):
        """``kestrel terminate``'s SIGKILL wait and the lifespan's deadline for
        retained remote work come from one value (#4028), and the lifespan's
        deadline leaves the graceful window and a reserve before SIGKILL."""
        budget = process_manager.HOST_SHUTDOWN_BUDGET_SECONDS
        assert process_manager.SERVER_TERMINATE_TIMEOUT_SECONDS == budget
        assert process_manager.HOST_SHUTDOWN_REMOTE_WORK_SECONDS == (
            budget - process_manager.HOST_SHUTDOWN_RESERVE_SECONDS
        )
        assert process_manager.HOST_SHUTDOWN_REMOTE_WORK_SECONDS > 0
        assert (
            process_manager.HOST_SHUTDOWN_RESERVE_SECONDS
            > process_manager.SERVER_GRACEFUL_SHUTDOWN_SECONDS
        )

    def test_start_agent_launches_the_server_command(self, pm):
        cfg = LocalAgentConfig(data_dir=Path("agent_data/claw"), port=8801)
        mock_process = MagicMock()
        mock_process.pid = 12345

        with patch("subprocess.Popen", return_value=mock_process) as mock_popen:
            pm.start_agent("claw", cfg, host_bind="127.0.0.1")

        assert mock_popen.call_args[0][0] == process_manager.server_command(
            "127.0.0.1", 8801
        )

    @pytest.mark.skipif(
        sys.platform == "win32", reason="SIGTERM is a POSIX stop signal"
    )
    def test_sigterm_runs_lifespan_shutdown_despite_an_open_stream(
        self, tmp_path, monkeypatch
    ):
        """The real uvicorn, launched with the real command's options.

        Without ``--timeout-graceful-shutdown`` uvicorn waits on the open
        stream for ever, so the stop escalated to SIGKILL and the
        application's shutdown never ran (#3781).
        """
        import signal
        import socket

        monkeypatch.setattr(process_manager, "SERVER_GRACEFUL_SHUTDOWN_SECONDS", 1)
        (tmp_path / "stream_app.py").write_text(_STREAMING_APP)
        marker = tmp_path / "lifespan-shutdown.marker"
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]

        cmd = process_manager.server_command("127.0.0.1", port)
        cmd[cmd.index("kestrel_sovereign.server:app")] = "stream_app:app"
        child_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        child_env["LIFESPAN_SHUTDOWN_MARKER"] = str(marker)
        server_log = tmp_path / "server.log"
        with open(server_log, "wb") as log:
            server = subprocess.Popen(
                cmd, cwd=tmp_path, env=child_env, stdout=log, stderr=subprocess.STDOUT
            )
        stream = None
        try:
            deadline = time.monotonic() + 30
            while True:
                try:
                    stream = socket.create_connection(("127.0.0.1", port), timeout=1)
                    break
                except OSError:
                    if server.poll() is not None or time.monotonic() > deadline:
                        pytest.fail(f"test server never listened: {server_log.read_text()}")
                    time.sleep(0.1)
            stream.settimeout(5)
            stream.sendall(b"GET /events HTTP/1.1\r\nHost: test\r\n\r\n")
            assert b"200" in stream.recv(4096), "the stream did not start"

            server.send_signal(signal.SIGTERM)
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pytest.fail(
                    "uvicorn kept waiting on the open stream after SIGTERM: "
                    f"{server_log.read_text()}"
                )
            assert marker.read_text() == "ran", server_log.read_text()
        finally:
            if stream is not None:
                stream.close()
            if server.poll() is None:
                server.kill()
                server.wait()


class TestWaitForExit:
    def test_returns_true_once_the_process_is_gone(self):
        exited = subprocess.Popen([sys.executable, "-c", "pass"])
        exited.wait()

        assert ProcessManager.wait_for_exit(exited.pid, timeout=5) is True

    def test_returns_false_when_the_deadline_passes_first(self):
        started = time.monotonic()

        assert ProcessManager.wait_for_exit(os.getpid(), timeout=0.2) is False
        assert time.monotonic() - started >= 0.2


class TestLogRotation:
    """A full log is set aside at launch, never while a server writes it."""

    @staticmethod
    def _sized(path: Path, size: int, text: str = "") -> Path:
        path.write_text(text)
        os.truncate(path, max(size, len(text)))
        return path

    def test_a_log_below_the_threshold_is_left_alone(self, tmp_path):
        log = self._sized(tmp_path / "host.log", 99, "keep")

        assert process_manager.rotate_log_file(log, max_bytes=100) is False
        assert log.read_text().startswith("keep")
        assert not (tmp_path / "host.log.1").exists()

    def test_a_missing_log_is_not_an_error(self, tmp_path):
        assert process_manager.rotate_log_file(tmp_path / "host.log") is False

    def test_a_full_log_becomes_the_first_generation(self, tmp_path):
        log = self._sized(tmp_path / "host.log", 100, "current")

        assert process_manager.rotate_log_file(log, max_bytes=100) is True
        assert not log.exists()
        assert (tmp_path / "host.log.1").read_text().startswith("current")

    def test_generations_shift_and_the_oldest_is_dropped(self, tmp_path):
        log = self._sized(tmp_path / "host.log", 100, "current")
        for n in (1, 2, 3):
            (tmp_path / f"host.log.{n}").write_text(f"gen{n}")
        unrelated = tmp_path / "host.log.before-1433"
        unrelated.write_text("operator copy")

        assert process_manager.rotate_log_file(log, max_bytes=100, backups=3)
        assert (tmp_path / "host.log.1").read_text().startswith("current")
        assert (tmp_path / "host.log.2").read_text() == "gen1"
        assert (tmp_path / "host.log.3").read_text() == "gen2"
        assert not (tmp_path / "host.log.4").exists()
        assert unrelated.read_text() == "operator copy"

    def test_at_least_one_backup_is_kept(self, tmp_path):
        with pytest.raises(ValueError):
            process_manager.rotate_log_file(tmp_path / "host.log", backups=0)

    def test_detached_launch_rotates_a_full_log_before_the_child_writes(
        self, pm, tmp_path, owned_detached_process,
    ):
        log = self._sized(
            tmp_path / "host.log",
            process_manager.LOG_ROTATION_MAX_BYTES,
            "previous lifetime\n",
        )
        pm._spawn_detached(
            cmd=[sys.executable, "-c", "print('new lifetime')"],
            env={"PATH": os.environ.get("PATH", "")},
            log_file=log,
            pid_file=tmp_path / "host.pid",
        )
        deadline = time.monotonic() + 10
        while "new lifetime" not in (log.read_text() if log.exists() else ""):
            assert time.monotonic() < deadline, "the child never wrote"
            time.sleep(0.05)
        assert log.read_text() == "new lifetime\n"
        assert (tmp_path / "host.log.1").read_text().startswith("previous lifetime")

    def test_a_log_that_cannot_be_rotated_does_not_stop_the_launch(
        self, pm, tmp_path, caplog
    ):
        """On Windows a viewer can hold the log open without delete sharing,
        and the rename is refused. The launch appends to the log instead."""
        log = self._sized(
            tmp_path / "agent.log",
            process_manager.LOG_ROTATION_MAX_BYTES,
            "previous lifetime\n",
        )
        refused = PermissionError(13, "The process cannot access the file")
        with patch.object(process_manager.os, "replace", side_effect=refused), \
             patch.object(subprocess, "Popen", return_value=MagicMock(pid=1)) as popen, \
             patch("threading.Thread"), \
             caplog.at_level("WARNING", logger=process_manager.__name__):
            pm._spawn(
                cmd=["python", "-c", "pass"],
                env={},
                log_file=log,
                pid_file=tmp_path / "agent.pid",
            )

        popen.assert_called_once()
        assert log.read_text().startswith("previous lifetime")
        assert f"Could not rotate {log}" in caplog.text

    def test_piped_launch_rotates_a_full_log_too(self, pm, tmp_path):
        log = self._sized(
            tmp_path / "agent.log", process_manager.LOG_ROTATION_MAX_BYTES
        )
        with patch.object(subprocess, "Popen", return_value=MagicMock(pid=1)), \
             patch("threading.Thread"):
            pm._spawn(
                cmd=["python", "-c", "pass"],
                env={},
                log_file=log,
                pid_file=tmp_path / "agent.pid",
            )

        assert not log.exists()
        assert (tmp_path / "agent.log.1").exists()
