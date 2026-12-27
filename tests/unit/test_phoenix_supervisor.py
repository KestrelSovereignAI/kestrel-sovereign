"""Tests for the host-supervised Phoenix subprocess + reverse proxy (#2570).

No real Phoenix is needed: the subprocess is stubbed and the reverse proxy is
driven through an ``httpx.MockTransport`` upstream.
``tests.shared.phoenix_processes`` replaces the process table, listener lookup,
bind probe and HTTP probe, so no test reads, signals or binds anything it did
not create itself. The exceptions are self-owned. The sidecar-permission test
spawns a tiny real Python child (not Phoenix) that writes three files and
exits before ``stop()``; the harness swallows any signal sent to it. The
real-lifespan tests start the whole host in-process and rely on the suite's
conftest isolation, not on this harness alone.
"""

import builtins
import errno
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from kestrel_sovereign import phoenix_supervisor as ps
from tests.shared import app_state as shared_app_state
from tests.shared.phoenix_processes import LOOPBACK, install_phoenix_harness


def _mode(path):
    return path.stat().st_mode & 0o777


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


class _StubPopen:
    """Minimal stand-in for ``subprocess.Popen`` — no real process.

    It appears in the harness's fake process table while it "runs", so the
    supervisor can identify the child it just launched.
    """

    instances: list = []
    table = None

    def __init__(self, argv, **kwargs):
        self.argv = argv
        self.kwargs = kwargs
        self.pid = 4321
        self._alive = True
        self.signals: list = []
        _StubPopen.instances.append(self)
        if _StubPopen.table is not None:
            _StubPopen.table.add(self.pid, started_at=4321.0)

    def _exit(self):
        self._alive = False
        if _StubPopen.table is not None:
            _StubPopen.table.processes.pop(self.pid, None)

    def poll(self):
        return None if self._alive else 0

    def send_signal(self, sig):
        self.signals.append(sig)
        self._exit()

    def terminate(self):
        self._exit()

    def kill(self):
        self._exit()

    def wait(self, timeout=None):
        self._exit()
        return 0


@pytest.fixture(autouse=True)
def phoenix_harness(monkeypatch):
    """Every test here runs against fake OS facts (see module docstring)."""
    harness = install_phoenix_harness(monkeypatch)
    monkeypatch.setattr(_StubPopen, "table", harness.table)
    _StubPopen.instances.clear()
    return harness


def _write_record(sup, pid, started_at, *, birth_id=None):
    """Write the identity record a supervisor of this store writes for ``pid``.

    By default it carries the kernel birth identity the fake table holds for
    ``pid``: the record of the process running as ``pid`` now.
    """
    process = sup._processes.processes.get(pid)
    fields = {
        "pid": pid,
        "started_at": started_at,
        "root": str(sup.working_dir),
        "port": sup.port,
        "grpc_port": sup.grpc_port,
    }
    birth = birth_id or (process.birth_id if process else None)
    if birth:
        fields["birth_id"] = birth
    sup.working_dir.mkdir(parents=True, exist_ok=True)
    sup.pid_file.write_text(json.dumps(fields))


def _running_supervisor(tmp_path, *, root_path="/phoenix", transport=None):
    """A supervisor whose own child runs and holds both of its ports, wired to
    a mock upstream if given."""
    sup = ps.PhoenixSupervisor(
        working_dir=tmp_path / "phoenix",
        port=6006,
        grpc_port=4317,
        root_path=root_path,
    )
    sup.process = _StubPopen(["stub"])
    sup._spawned_identity = sup._processes.add(
        sup.process.pid,
        started_at=4321.0,
        listening={(LOOPBACK, 6006), ("::", 4317)},
    )
    if transport is not None:
        sup._client = httpx.AsyncClient(transport=transport, follow_redirects=False)
    return sup


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------


def test_defaults(monkeypatch):
    monkeypatch.delenv("KESTREL_PHOENIX_PORT", raising=False)
    monkeypatch.delenv("KESTREL_PHOENIX_GRPC_PORT", raising=False)
    assert ps.phoenix_port() == 6006
    assert ps.phoenix_grpc_port() == 4317


def test_port_overrides(monkeypatch):
    monkeypatch.setenv("KESTREL_PHOENIX_PORT", "7007")
    monkeypatch.setenv("KESTREL_PHOENIX_GRPC_PORT", "5555")
    assert ps.phoenix_port() == 7007
    assert ps.phoenix_grpc_port() == 5555


def test_port_readers_take_a_childs_environment(monkeypatch):
    monkeypatch.setenv("KESTREL_PHOENIX_PORT", "7007")
    monkeypatch.setenv("KESTREL_PHOENIX_GRPC_PORT", "5555")
    child = {"KESTREL_PHOENIX_PORT": "6206", "KESTREL_PHOENIX_GRPC_PORT": "4517"}
    assert (ps.phoenix_port(child), ps.phoenix_grpc_port(child)) == (6206, 4517)
    assert (ps.phoenix_port({}), ps.phoenix_grpc_port({})) == (6006, 4317)


def test_enabled_requires_installed(monkeypatch):
    # Not importable in CI → disabled regardless of the flag.
    monkeypatch.setattr(ps, "phoenix_available", lambda: False)
    monkeypatch.delenv("KESTREL_PHOENIX_ENABLED", raising=False)
    assert ps.phoenix_enabled() is False


def test_enabled_when_installed(monkeypatch):
    monkeypatch.setattr(ps, "phoenix_available", lambda: True)
    monkeypatch.delenv("KESTREL_PHOENIX_ENABLED", raising=False)
    assert ps.phoenix_enabled() is True


def test_opt_out_flag(monkeypatch):
    monkeypatch.setattr(ps, "phoenix_available", lambda: True)
    monkeypatch.setenv("KESTREL_PHOENIX_ENABLED", "0")
    assert ps.phoenix_enabled() is False


def test_supervision_suppressed_under_pytest(monkeypatch):
    # Installed + not opted out, but we ARE under pytest → the lifespan must
    # NOT spawn a real Phoenix subprocess (issue #2570: no real Phoenix in CI).
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: True)
    assert ps._running_under_pytest() is True
    assert ps.should_supervise_phoenix() is False


def test_supervision_active_outside_pytest(monkeypatch):
    # Simulate a real host process (not under pytest) with Phoenix installed.
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: True)
    monkeypatch.setattr(ps, "_running_under_pytest", lambda: False)
    assert ps.should_supervise_phoenix() is True


def test_supervision_off_when_disabled_outside_pytest(monkeypatch):
    # Not under pytest, but Phoenix not enabled → still no supervision.
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: False)
    monkeypatch.setattr(ps, "_running_under_pytest", lambda: False)
    assert ps.should_supervise_phoenix() is False


def test_default_working_dir_is_outside_source_checkout(tmp_path, monkeypatch):
    source = tmp_path / "source-checkout"
    (source / "kestrel_sovereign").mkdir(parents=True)
    (source / "kestrel_sovereign" / "__init__.py").write_text("")
    fake_home = tmp_path / "operator-home"
    fake_home.mkdir()
    monkeypatch.chdir(source)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("KESTREL_HOME", raising=False)
    monkeypatch.delenv(ps.PHOENIX_WORKING_DIR_ENV, raising=False)

    assert ps.phoenix_working_dir() == (
        fake_home / ".kestrel" / "host-data" / "phoenix"
    ).resolve()
    assert source not in ps.phoenix_working_dir().parents


def test_working_dir_honours_explicit_home_and_override(tmp_path, monkeypatch):
    explicit_home = tmp_path / "explicit-home"
    monkeypatch.setenv("KESTREL_HOME", str(explicit_home))
    monkeypatch.delenv(ps.PHOENIX_WORKING_DIR_ENV, raising=False)
    assert ps.phoenix_working_dir() == (
        explicit_home / "host-data" / "phoenix"
    ).resolve()

    override = tmp_path / "dedicated-phoenix-volume"
    monkeypatch.setenv(ps.PHOENIX_WORKING_DIR_ENV, str(override))
    assert ps.phoenix_working_dir() == override.resolve()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode contract")
def test_explicit_working_dir_override_does_not_restrict_parent_or_migrate(
    tmp_path, monkeypatch,
):
    home = tmp_path / "kestrel-home"
    legacy = home / "phoenix"
    legacy.mkdir(parents=True)
    (legacy / "phoenix.db").write_text("legacy")
    shared_parent = tmp_path / "shared-volume"
    shared_parent.mkdir()
    # chmod, not mkdir(mode=...): mkdir's mode is masked by the process umask,
    # so under a 0o077 umask this deliberately-loose parent was created 0o700
    # and the closing assertion failed against the test's own setup.
    shared_parent.chmod(0o755)
    override = shared_parent / "phoenix"
    monkeypatch.setenv("KESTREL_HOME", str(home))
    monkeypatch.setenv(ps.PHOENIX_WORKING_DIR_ENV, str(override))

    supervisor = ps.PhoenixSupervisor()
    supervisor.prepare_storage()

    assert supervisor.working_dir == override.resolve()
    assert _mode(override) == 0o700
    assert _mode(shared_parent) == 0o755
    assert legacy.exists()


# ---------------------------------------------------------------------------
# Project defaulting (the OTLP endpoint is never auto-set, #4668)
# ---------------------------------------------------------------------------


def test_autowire_project_sets_when_unset():
    # Default the fleet-scoped Phoenix project when the operator hasn't pinned one
    # (obs#32) — host + spawned agents group under "kestrel-fleet" not "default".
    env = {}
    assert ps.autowire_otel_project(env) == "kestrel-fleet"
    assert env["KESTREL_OTEL_PROJECT"] == "kestrel-fleet"
    assert ps.DEFAULT_OTEL_PROJECT == "kestrel-fleet"


def test_autowire_project_respects_operator_value():
    env = {"KESTREL_OTEL_PROJECT": "my-project"}
    assert ps.autowire_otel_project(env) is None
    assert env["KESTREL_OTEL_PROJECT"] == "my-project"


# ---------------------------------------------------------------------------
# build_env
# ---------------------------------------------------------------------------


def test_build_env_root_path(tmp_path):
    sup = ps.PhoenixSupervisor(
        working_dir=tmp_path, port=6006, grpc_port=4317, root_path="/phoenix"
    )
    env = sup.build_env(base_env={})
    assert env["PHOENIX_HOST"] == "127.0.0.1"
    assert env["PHOENIX_PORT"] == "6006"
    assert env["PHOENIX_GRPC_PORT"] == "4317"
    assert env["PHOENIX_WORKING_DIR"] == str(tmp_path)
    assert env["PHOENIX_HOST_ROOT_PATH"] == "/phoenix"
    assert env["PHOENIX_SQL_DATABASE_URL"].startswith("sqlite:///")


def test_build_env_fallback_drops_root_path(tmp_path):
    sup = ps.PhoenixSupervisor(working_dir=tmp_path, root_path="")
    env = sup.build_env(base_env={"PHOENIX_HOST_ROOT_PATH": "/stale"})
    assert "PHOENIX_HOST_ROOT_PATH" not in env


def test_build_env_disables_external_telemetry(tmp_path):
    # The supervised child must have Phoenix's external telemetry pixels
    # (FullStory + Scarf.sh) turned off so the sovereign backend never phones
    # home and the embedded UI stops emitting ERR_BLOCKED_BY_CLIENT noise.
    # PHOENIX_TELEMETRY_ENABLED parses only the literal "true"/"false".
    sup = ps.PhoenixSupervisor(working_dir=tmp_path, root_path="/phoenix")
    env = sup.build_env(base_env={})
    assert env["PHOENIX_TELEMETRY_ENABLED"] == "false"


def test_build_env_telemetry_operator_override(tmp_path):
    # setdefault: an operator who explicitly wants the pixels can opt back in.
    sup = ps.PhoenixSupervisor(working_dir=tmp_path, root_path="/phoenix")
    env = sup.build_env(base_env={"PHOENIX_TELEMETRY_ENABLED": "true"})
    assert env["PHOENIX_TELEMETRY_ENABLED"] == "true"


# ---------------------------------------------------------------------------
# Subprocess lifecycle (stubbed process)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode contract")
def test_prepare_storage_hardens_existing_tree(tmp_path):
    working_dir = tmp_path / "phx"
    nested = working_dir / "nested"
    nested.mkdir(parents=True)
    files = [
        working_dir / "phoenix.log",
        working_dir / "phoenix.db",
        working_dir / "phoenix.db-wal",
        working_dir / "phoenix.db-shm",
        working_dir / "phoenix.pid",
        nested / "trace-cache",
    ]
    for path in files:
        path.write_text("sensitive")
        path.chmod(0o666)
    working_dir.chmod(0o777)
    nested.chmod(0o777)

    ps.PhoenixSupervisor(working_dir=working_dir).prepare_storage()

    assert _mode(working_dir) == 0o700
    assert _mode(nested) == 0o700
    assert all(_mode(path) == 0o600 for path in files)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode contract")
def test_prepare_storage_migrates_legacy_project_store(tmp_path, monkeypatch):
    home = tmp_path / "kestrel-home"
    legacy = home / "phoenix"
    legacy.mkdir(parents=True)
    for name in (
        "phoenix.log",
        "phoenix.db",
        "phoenix.db-wal",
        "phoenix.db-shm",
    ):
        path = legacy / name
        path.write_text(name)
        path.chmod(0o644)
    legacy.chmod(0o755)
    monkeypatch.setenv("KESTREL_HOME", str(home))
    monkeypatch.delenv(ps.PHOENIX_WORKING_DIR_ENV, raising=False)

    sup = ps.PhoenixSupervisor()
    sup.prepare_storage()

    assert not legacy.exists()
    assert sup.working_dir == (home / "host-data" / "phoenix").resolve()
    assert _mode(sup.working_dir.parent) == 0o700
    assert _mode(sup.working_dir) == 0o700
    assert all(
        _mode(sup.working_dir / name) == 0o600
        for name in ("phoenix.log", "phoenix.db", "phoenix.db-wal", "phoenix.db-shm")
    )


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode contract")
def test_prepare_storage_cross_filesystem_migration_uses_private_staging(
    tmp_path, monkeypatch,
):
    home = tmp_path / "kestrel-home"
    legacy = home / "phoenix"
    legacy.mkdir(parents=True)
    (legacy / "phoenix.db").write_text("history")
    (legacy / "phoenix.db").chmod(0o644)
    legacy.chmod(0o755)
    monkeypatch.setenv("KESTREL_HOME", str(home))
    monkeypatch.delenv(ps.PHOENIX_WORKING_DIR_ENV, raising=False)
    real_replace = ps.os.replace

    def _replace_with_one_cross_device_failure(source, destination):
        if Path(source) == legacy:
            raise OSError(errno.EXDEV, "cross-device link")
        return real_replace(source, destination)

    monkeypatch.setattr(ps.os, "replace", _replace_with_one_cross_device_failure)
    sup = ps.PhoenixSupervisor()
    sup.prepare_storage()

    assert not legacy.exists()
    assert (sup.working_dir / "phoenix.db").read_text() == "history"
    assert _mode(sup.working_dir) == 0o700
    assert _mode(sup.working_dir / "phoenix.db") == 0o600
    assert not list(sup.working_dir.parent.glob(".phoenix-migrate-*"))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode contract")
def test_prepare_storage_fails_closed_when_legacy_and_destination_both_exist(
    tmp_path, monkeypatch,
):
    home = tmp_path / "kestrel-home"
    legacy = home / "phoenix"
    destination = home / "host-data" / "phoenix"
    legacy.mkdir(parents=True)
    destination.mkdir(parents=True)
    (legacy / "phoenix.db").write_text("legacy")
    (destination / "phoenix.db").write_text("new")
    monkeypatch.setenv("KESTREL_HOME", str(home))
    monkeypatch.delenv(ps.PHOENIX_WORKING_DIR_ENV, raising=False)

    with pytest.raises(ps.PhoenixStorageError, match="both legacy Phoenix storage"):
        ps.PhoenixSupervisor().prepare_storage()

    # Disclosure is contained before the ambiguous migration is rejected.
    assert _mode(legacy) == 0o700
    assert _mode(legacy / "phoenix.db") == 0o600
    assert _mode(destination) == 0o700
    assert _mode(destination / "phoenix.db") == 0o600


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX PID contract")
def test_prepare_storage_contains_but_does_not_move_live_legacy_store(
    tmp_path, monkeypatch,
):
    home = tmp_path / "kestrel-home"
    legacy = home / "phoenix"
    legacy.mkdir(parents=True)
    (legacy / "phoenix.db").write_text("live")
    (legacy / "phoenix.pid").write_text(str(os.getpid()))
    legacy.chmod(0o755)
    (legacy / "phoenix.db").chmod(0o644)
    (legacy / "phoenix.pid").chmod(0o644)
    monkeypatch.setenv("KESTREL_HOME", str(home))
    monkeypatch.delenv(ps.PHOENIX_WORKING_DIR_ENV, raising=False)

    with pytest.raises(ps.PhoenixStorageError, match="belongs to live PID"):
        ps.PhoenixSupervisor().prepare_storage()

    assert legacy.exists()
    assert _mode(legacy) == 0o700
    assert _mode(legacy / "phoenix.db") == 0o600
    assert _mode(legacy / "phoenix.pid") == 0o600


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink contract")
def test_prepare_storage_rejects_symlinked_content(tmp_path):
    working_dir = tmp_path / "phx"
    outside = tmp_path / "outside"
    working_dir.mkdir()
    outside.write_text("do not follow")
    (working_dir / "phoenix.db").symlink_to(outside)

    with pytest.raises(ps.PhoenixStorageError, match="symbolic link"):
        ps.PhoenixSupervisor(working_dir=working_dir).prepare_storage()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX hard-link contract")
def test_prepare_storage_rejects_multiply_linked_content(tmp_path):
    working_dir = tmp_path / "phx"
    working_dir.mkdir()
    outside = tmp_path / "outside-copy"
    (working_dir / "phoenix.db").write_text("shared trace data")
    os.link(working_dir / "phoenix.db", outside)

    with pytest.raises(ps.PhoenixStorageError, match="hard links"):
        ps.PhoenixSupervisor(working_dir=working_dir).prepare_storage()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink contract")
def test_prepare_storage_rejects_symlinked_working_directory(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    working_dir = tmp_path / "phx"
    working_dir.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ps.PhoenixStorageError, match="real directory"):
        ps.PhoenixSupervisor(working_dir=working_dir).prepare_storage()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX umask contract")
def test_child_created_database_sidecars_are_private_under_permissive_umask(
    tmp_path, monkeypatch, phoenix_harness,
):
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: True)
    monkeypatch.setattr(ps.PhoenixSupervisor, "is_healthy", lambda self, **k: False)
    real_popen = ps.subprocess.Popen

    def identified_popen(*args, **kwargs):
        # A real (tiny, non-Phoenix) child; the fake table names it so the
        # supervisor can record its identity without consulting the OS.
        child = real_popen(*args, **kwargs)
        phoenix_harness.table.add(child.pid)
        return child

    monkeypatch.setattr(ps.subprocess, "Popen", identified_popen)
    working_dir = tmp_path / "phx"
    sup = ps.PhoenixSupervisor(working_dir=working_dir, root_path="/phoenix")
    child_code = (
        "import os; from pathlib import Path; "
        "p=Path(os.environ['PHOENIX_WORKING_DIR']); "
        "[(p / n).write_text('sensitive') for n in "
        "('phoenix.db','phoenix.db-wal','phoenix.db-shm')]"
    )
    monkeypatch.setattr(
        sup, "build_command", lambda: [sys.executable, "-c", child_code]
    )

    previous_umask = os.umask(0)
    try:
        assert sup.start(wait_for_health=False) is True
    finally:
        os.umask(previous_umask)
    sup.process.wait(timeout=10)

    assert _mode(working_dir) == 0o700
    for name in (
        "phoenix.log",
        "phoenix.pid",
        "phoenix.db",
        "phoenix.db-wal",
        "phoenix.db-shm",
    ):
        assert _mode(working_dir / name) == 0o600
    sup.stop()


def test_start_disables_tracing_when_storage_cannot_be_secured(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: True)
    monkeypatch.setattr(
        ps,
        "_secure_storage_tree",
        lambda _path: (_ for _ in ()).throw(ps.PhoenixStorageError("denied")),
    )
    spawned = []
    monkeypatch.setattr(ps.subprocess, "Popen", lambda *a, **k: spawned.append(a))

    sup = ps.PhoenixSupervisor(working_dir=tmp_path / "phx")
    assert sup.start(wait_for_health=False) is False
    assert spawned == []
    assert sup.process is None


def test_start_reaps_child_when_private_pid_file_cannot_be_written(
    tmp_path, monkeypatch,
):
    _StubPopen.instances.clear()
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: True)
    monkeypatch.setattr(ps.PhoenixSupervisor, "is_healthy", lambda self, **k: False)
    monkeypatch.setattr(ps.subprocess, "Popen", _StubPopen)
    monkeypatch.setattr(
        ps,
        "_open_private_file",
        lambda *a, **k: (_ for _ in ()).throw(ps.PhoenixStorageError("denied"))
        if "phoenix.pid" in Path(a[0]).name
        else os.open(a[0], a[1], 0o600),
    )

    sup = ps.PhoenixSupervisor(working_dir=tmp_path / "phx", root_path="/phoenix")
    assert sup.start(wait_for_health=False) is False

    child = _StubPopen.instances[-1]
    assert child.poll() is not None
    assert sup.process is None


def test_start_and_stop_lifecycle(tmp_path, monkeypatch):
    _StubPopen.instances.clear()
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: True)
    imported = []
    original_import = builtins.__import__

    def reject_parent_phoenix_import(name, *args, **kwargs):
        if name == "phoenix" or name.startswith("phoenix."):
            imported.append(name)
            raise ImportError("Phoenix belongs in its supervised child")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_parent_phoenix_import)
    monkeypatch.setattr(ps.subprocess, "Popen", _StubPopen)
    # No Phoenix already serving the port → adopt-or-reap falls through to spawn.
    monkeypatch.setattr(ps.PhoenixSupervisor, "is_healthy", lambda self, **k: False)

    sup = ps.PhoenixSupervisor(working_dir=tmp_path / "phx", port=6006)
    assert sup.start(wait_for_health=False) is True
    assert imported == [], "Starting supervision must not import Phoenix into the host"
    assert sup.running is True
    assert sup.root_path == "/phoenix"
    # Launched with the phoenix serve argv.
    assert _StubPopen.instances[-1].argv == sup.build_command()
    # Identity record (PID + start time) tracked on disk, privately.
    record = json.loads(sup.pid_file.read_text())
    assert record["pid"] == 4321
    assert record["started_at"] == 4321.0
    assert record["root"] == str(sup.working_dir)
    assert record["birth_id"] == sup._processes.processes[4321].birth_id
    assert _mode(sup.pid_file) == 0o600
    assert not list(sup.working_dir.glob(".phoenix.pid.*"))  # no staging left

    sup.stop()
    assert sup.running is False
    assert not sup.pid_file.exists()


def test_start_preserves_an_explicit_empty_root_path(tmp_path, monkeypatch):
    _StubPopen.instances.clear()
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: True)
    monkeypatch.setattr(ps.subprocess, "Popen", _StubPopen)
    monkeypatch.setattr(ps.PhoenixSupervisor, "is_healthy", lambda self, **k: False)

    sup = ps.PhoenixSupervisor(working_dir=tmp_path / "phx", root_path="")
    assert sup.start(wait_for_health=False) is True
    assert sup.root_path == ""


def test_start_skips_when_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: False)
    called = {"popen": False}

    def _boom(*a, **k):
        called["popen"] = True

    monkeypatch.setattr(ps.subprocess, "Popen", _boom)

    sup = ps.PhoenixSupervisor(working_dir=tmp_path / "phx")
    assert sup.start(wait_for_health=False) is False
    assert sup.running is False
    assert called["popen"] is False


# ---------------------------------------------------------------------------
# Orphans and collisions across restarts (#2589): handle-only ownership
# ---------------------------------------------------------------------------


def test_serving_orphan_of_this_store_is_refused_not_adopted(
    tmp_path, monkeypatch, phoenix_harness,
):
    """A hard-killed host leaks a still-serving child whose identity is in the
    record. The successor neither adopts nor signals it (handle-only
    ownership) and spawns nothing: it fails closed and names the orphan."""
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: True)
    monkeypatch.setattr(ps.subprocess, "Popen", _StubPopen)
    phoenix_harness.table.add(9999, started_at=50.0)
    phoenix_harness.serve(9999, [6006])
    phoenix_harness.healthy_ports.add(6006)

    sup = ps.PhoenixSupervisor(working_dir=tmp_path / "phx", port=6006)
    _write_record(sup, 9999, 50.0)
    recorded = sup.pid_file.read_text()

    with pytest.raises(ps.PhoenixOwnershipError, match="orphaned Phoenix"):
        sup.reconcile_storage_conflict()
    assert sup.start(wait_for_health=False) is False
    assert _StubPopen.instances == []
    assert sup.process is None
    assert sup.owns_collector() is False
    assert sup.pid_file.read_text() == recorded  # evidence kept
    assert phoenix_harness.table.delivered == []
    assert phoenix_harness.probed_ports == []


def test_listener_not_matching_record_fails_closed_without_signals(
    tmp_path, monkeypatch, phoenix_harness,
):
    """The record names a live process (200) and another (100) holds the port.
    Neither is signalled and no child is spawned."""
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: True)
    monkeypatch.setattr(ps.subprocess, "Popen", _StubPopen)
    phoenix_harness.table.add(100, started_at=10.0)
    phoenix_harness.table.add(200, started_at=20.0)
    phoenix_harness.serve(100, [6006])
    phoenix_harness.healthy_ports.add(6006)

    sup = ps.PhoenixSupervisor(working_dir=tmp_path / "phx", port=6006)
    _write_record(sup, 200, 20.0)

    assert sup.start(wait_for_health=False) is False
    assert phoenix_harness.table.delivered == []
    assert _StubPopen.instances == []
    assert phoenix_harness.probed_ports == []
    assert json.loads(sup.pid_file.read_text())["pid"] == 200  # evidence kept


def test_hung_orphan_of_this_store_is_refused_not_stopped(
    tmp_path, monkeypatch, phoenix_harness,
):
    """The record names a live child of an earlier run that no longer serves
    the port. Automatic cleanup of it is gone with adoption: the successor
    refuses rather than signal a process it did not spawn."""
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: True)
    monkeypatch.setattr(ps.subprocess, "Popen", _StubPopen)
    phoenix_harness.table.add(5150, started_at=77.0)

    sup = ps.PhoenixSupervisor(working_dir=tmp_path / "phx", port=6006)
    _write_record(sup, 5150, 77.0)

    assert sup.start(wait_for_health=False) is False
    assert phoenix_harness.table.delivered == []
    assert 5150 in phoenix_harness.table.processes
    assert _StubPopen.instances == []
    assert sup.pid_file.exists()


def test_stale_record_is_discarded_and_a_child_spawned(
    tmp_path, monkeypatch, phoenix_harness,
):
    """The recorded child is gone: the record is stale, is removed without
    signalling anyone, and a fresh child is spawned and recorded."""
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: True)
    monkeypatch.setattr(ps.subprocess, "Popen", _StubPopen)

    sup = ps.PhoenixSupervisor(working_dir=tmp_path / "phx", port=6006)
    _write_record(sup, 5150, 77.0)  # PID 5150 is not running

    assert sup.start(wait_for_health=False) is True
    assert phoenix_harness.table.delivered == []
    assert len(_StubPopen.instances) == 1
    assert json.loads(sup.pid_file.read_text())["pid"] == 4321


# ---------------------------------------------------------------------------
# Legacy-store custody vs port collisions (#2690)
# ---------------------------------------------------------------------------


def _legacy_home(tmp_path, monkeypatch, *, legacy_pid=None):
    """A default-resolver supervisor with a legacy project store on disk.

    ``KESTREL_HOME`` doubles as the project dir, so the legacy store resolves
    to ``<home>/phoenix`` and the private store to ``<home>/host-data/phoenix``.
    """
    home = tmp_path / "kestrel-home"
    legacy = home / "phoenix"
    legacy.mkdir(parents=True)
    (legacy / "phoenix.db").write_text("legacy-history")
    if legacy_pid is not None:
        (legacy / "phoenix.pid").write_text(str(legacy_pid))
    monkeypatch.setenv("KESTREL_HOME", str(home))
    monkeypatch.delenv(ps.PHOENIX_WORKING_DIR_ENV, raising=False)
    return home, legacy


@pytest.mark.parametrize(
    ("record", "refusal"),
    [
        ("json-live", "belongs to live PID 24680"),
        ("malformed", "not migrated while its PID record cannot be read"),
        ("json-gone", None),
    ],
)
def test_the_legacy_record_is_read_as_this_stores_own_record_is(
    tmp_path, monkeypatch, phoenix_harness, record, refusal,
):
    """A JSON record (one this version wrote while an override pointed at the
    legacy path) naming a live Phoenix on other ports, or a record that cannot
    be read, defers the migration and leaves the store in place (rv-4668-1
    Q3). A JSON record naming a process that is gone lets it migrate."""
    home, legacy = _legacy_home(tmp_path, monkeypatch)
    if record == "json-live":
        phoenix_harness.table.add(24680, started_at=246.0)
    if record == "malformed":
        text = "{not a record"
    else:
        text = json.dumps(
            {"pid": 24680, "started_at": 246.0, "root": str(legacy),
             "port": 6106, "grpc_port": 4417}
        )
    (legacy / "phoenix.pid").write_text(text)
    sup = ps.PhoenixSupervisor()

    if refusal is None:
        sup.prepare_storage()
        assert not legacy.exists()
        assert (sup.working_dir / "phoenix.db").read_text() == "legacy-history"
    else:
        with pytest.raises(ps.PhoenixStorageError, match=refusal):
            sup.prepare_storage()
        assert (legacy / "phoenix.db").read_text() == "legacy-history"
        assert (legacy / "phoenix.pid").read_text() == text
        assert not (home / "host-data" / "phoenix").exists()
    assert phoenix_harness.table.delivered == []


def test_reconcile_refuses_live_legacy_store_phoenix(
    tmp_path, monkeypatch, phoenix_harness,
):
    """A Phoenix still serving the legacy store holds the port: reconcile
    fails closed and signals nothing; the operator stops it, as the custody
    runbook says."""
    _home, legacy = _legacy_home(tmp_path, monkeypatch, legacy_pid=13579)
    phoenix_harness.table.add(13579)
    phoenix_harness.serve(13579, [6006])

    with pytest.raises(ps.PhoenixOwnershipError, match="legacy trace store is still present"):
        ps.PhoenixSupervisor().reconcile_storage_conflict()
    assert phoenix_harness.table.delivered == []
    assert legacy.exists()


def test_reconcile_refuses_unidentified_squatter(tmp_path, monkeypatch, phoenix_harness):
    _legacy_home(tmp_path, monkeypatch, legacy_pid=None)
    phoenix_harness.table.add(24680)
    phoenix_harness.serve(24680, [6006])

    with pytest.raises(ps.PhoenixOwnershipError, match="held by PID 24680"):
        ps.PhoenixSupervisor().reconcile_storage_conflict()
    assert phoenix_harness.table.delivered == []


def test_reconcile_noop_when_ports_free(tmp_path, monkeypatch, phoenix_harness):
    _legacy_home(tmp_path, monkeypatch, legacy_pid=13579)

    ps.PhoenixSupervisor().reconcile_storage_conflict()
    assert phoenix_harness.table.delivered == []


def test_reconcile_refuses_any_listener_for_explicit_working_dir(
    tmp_path, monkeypatch, phoenix_harness,
):
    """The collision gate is not limited to the legacy-migration case."""
    monkeypatch.setenv(ps.PHOENIX_WORKING_DIR_ENV, str(tmp_path / "dedicated"))
    phoenix_harness.table.add(999)
    phoenix_harness.serve(999, [6006])

    with pytest.raises(ps.PhoenixOwnershipError, match="did not spawn"):
        ps.PhoenixSupervisor().reconcile_storage_conflict()
    assert phoenix_harness.table.delivered == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX migration contract")
def test_start_refuses_live_legacy_phoenix_then_migrates_once_it_stops(
    tmp_path, monkeypatch, phoenix_harness,
):
    """#2690 acceptance, fail-closed form: while a legacy-store Phoenix holds
    the port, start() signals nothing, migrates nothing and spawns nothing.
    Once the operator stops it, the legacy store migrates to private
    host-data and a fresh private-store child is spawned."""
    home, legacy = _legacy_home(tmp_path, monkeypatch, legacy_pid=31337)
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: True)
    monkeypatch.setattr(ps.subprocess, "Popen", _StubPopen)
    phoenix_harness.table.add(31337)
    phoenix_harness.serve(31337, [6006])
    phoenix_harness.healthy_ports.add(6006)

    def snapshot():
        return {
            path.relative_to(legacy): (path.stat().st_mode, path.read_bytes() if path.is_file() else None)
            for path in [legacy, *legacy.rglob("*")]
        }

    before = snapshot()
    sup = ps.PhoenixSupervisor()
    assert sup.start(wait_for_health=False) is False
    assert phoenix_harness.table.delivered == []
    assert phoenix_harness.probed_ports == []
    assert str(legacy) in sup.last_refusal  # the operator is told which store
    assert snapshot() == before  # not migrated, not hardened, not touched
    assert not (home / "host-data" / "phoenix").exists()
    assert _StubPopen.instances == []

    # The operator stops the legacy Phoenix; the next start migrates + spawns.
    del phoenix_harness.table.processes[31337]
    phoenix_harness.healthy_ports.clear()

    assert sup.start(wait_for_health=False) is True
    assert not legacy.exists()
    assert sup.working_dir == (home / "host-data" / "phoenix").resolve()
    assert (sup.working_dir / "phoenix.db").read_text() == "legacy-history"
    assert len(_StubPopen.instances) == 1
    # The migrated bare legacy record named a dead PID: discarded as stale.
    assert json.loads(sup.pid_file.read_text())["pid"] == 4321


def test_clear_way_for_spawn_refuses_unknown_listener_after_legacy_migrated(
    tmp_path, monkeypatch, phoenix_harness,
):
    home = tmp_path / "kestrel-home"
    home.mkdir()  # NO legacy store present (already migrated on a prior boot)
    monkeypatch.setenv("KESTREL_HOME", str(home))
    monkeypatch.delenv(ps.PHOENIX_WORKING_DIR_ENV, raising=False)
    phoenix_harness.table.add(4444)
    phoenix_harness.serve(4444, [6006])
    phoenix_harness.healthy_ports.add(6006)

    sup = ps.PhoenixSupervisor()
    sup.working_dir.mkdir(parents=True, exist_ok=True)

    with pytest.raises(ps.PhoenixOwnershipError, match="held by PID 4444"):
        sup._clear_way_for_spawn()
    assert phoenix_harness.table.delivered == []
    assert not sup.pid_file.exists()


def test_clear_way_for_spawn_fails_closed_when_holder_unidentifiable(
    tmp_path, phoenix_harness,
):
    """The port is bound but no PID can be named (no psutil/lsof answer, or
    another user's process): refused, nothing signalled."""
    phoenix_harness.bound.add(6006)

    sup = ps.PhoenixSupervisor(working_dir=tmp_path / "phx", port=6006)
    with pytest.raises(ps.PhoenixOwnershipError, match="cannot be identified"):
        sup._clear_way_for_spawn()
    assert phoenix_harness.table.delivered == []


def test_port_listener_pids_use_process_manager_not_pidfile(tmp_path, monkeypatch):
    """Listener discovery goes through the shared
    ``ProcessManager.find_pids_on_port`` and never substitutes a recorded PID;
    the result only names holders in the refusal message."""
    from kestrel_sovereign.multi_agent.process_manager import ProcessManager

    sup = ps.PhoenixSupervisor(working_dir=tmp_path / "phx", port=6006)
    _write_record(sup, 9999, 1.0)

    monkeypatch.setattr(ProcessManager, "find_pids_on_port", staticmethod(lambda port: []))
    assert sup._port_listener_pids(6006) == []

    seen: list = []

    def _find(port):
        seen.append(port)
        return [1234]

    monkeypatch.setattr(ProcessManager, "find_pids_on_port", staticmethod(_find))
    assert sup._port_listener_pids(6006) == [1234]
    assert seen == [6006]


def test_reconcile_fails_closed_when_holder_unidentifiable(
    tmp_path, monkeypatch, phoenix_harness,
):
    """A legacy store is present and the port is bound, but no listener PID can
    be named. Reconcile fails CLOSED rather than letting the migration run."""
    _legacy_home(tmp_path, monkeypatch, legacy_pid=None)
    phoenix_harness.bound.add(6006)

    with pytest.raises(ps.PhoenixStorageError, match="cannot be identified"):
        ps.PhoenixSupervisor().reconcile_storage_conflict()
    assert phoenix_harness.table.delivered == []


# ---------------------------------------------------------------------------
# Reachability = health (#2589)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_is_reachable_true(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200)

    sup = _running_supervisor(
        tmp_path, root_path="/phoenix", transport=httpx.MockTransport(handler)
    )
    assert await sup.is_reachable() is True
    await sup.aclose()


@pytest.mark.asyncio
async def test_is_reachable_false_when_down(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("phoenix still starting")

    sup = _running_supervisor(
        tmp_path, root_path="/phoenix", transport=httpx.MockTransport(handler)
    )
    assert await sup.is_reachable() is False
    await sup.aclose()


# ---------------------------------------------------------------------------
# upstream_url
# ---------------------------------------------------------------------------


def test_upstream_url_strips_prefix_even_with_root_path(tmp_path):
    # ASGI root_path is for URL *generation* only — Phoenix's routing matches
    # the unprefixed path, so the proxy always forwards stripped.
    sup = _running_supervisor(tmp_path, root_path="/phoenix")
    assert (
        sup.upstream_url("v1/traces", "a=1")
        == "http://127.0.0.1:6006/v1/traces?a=1"
    )
    assert sup.upstream_url("") == "http://127.0.0.1:6006/"


def test_upstream_url_fallback(tmp_path):
    sup = _running_supervisor(tmp_path, root_path="")
    assert sup.upstream_url("foo") == "http://127.0.0.1:6006/foo"


# ---------------------------------------------------------------------------
# Embed cookie
# ---------------------------------------------------------------------------


def test_embed_cookie_roundtrip():
    secret = "super-secret"
    from starlette.requests import Request

    token = ps.mint_embed_token(secret, identity="jason")
    scope = {
        "type": "http",
        "headers": [(b"cookie", f"{ps.EMBED_COOKIE_NAME}={token}".encode())],
    }
    req = Request(scope)
    assert ps.verify_embed_cookie(req, secret) is True


def test_embed_cookie_rejects_wrong_secret():
    from starlette.requests import Request

    token = ps.mint_embed_token("secret-a")
    scope = {
        "type": "http",
        "headers": [(b"cookie", f"{ps.EMBED_COOKIE_NAME}={token}".encode())],
    }
    req = Request(scope)
    assert ps.verify_embed_cookie(req, "secret-b") is False


def test_embed_cookie_absent():
    from starlette.requests import Request

    req = Request({"type": "http", "headers": []})
    assert ps.verify_embed_cookie(req, "s") is False


# ---------------------------------------------------------------------------
# Reverse proxy unit (direct call)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_proxy_503_when_disabled():
    from starlette.requests import Request

    async def receive():
        return {"type": "http.request", "body": b""}

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/phoenix/",
        "query_string": b"",
        "headers": [],
    }
    req = Request(scope, receive)
    resp = await ps.proxy_to_phoenix(req, None, "")
    assert resp.status_code == 503


@pytest.mark.asyncio
async def test_proxy_streams_upstream(tmp_path):
    from starlette.requests import Request

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)

        async def body():
            yield b"<html>phoenix</html>"

        return httpx.Response(200, content=body())

    sup = _running_supervisor(
        tmp_path, root_path="/phoenix", transport=httpx.MockTransport(handler)
    )

    async def receive():
        return {"type": "http.request", "body": b""}

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/phoenix/",
        "query_string": b"",
        "headers": [],
    }
    req = Request(scope, receive)
    resp = await ps.proxy_to_phoenix(req, sup, "")

    body = b""
    async for chunk in resp.body_iterator:
        body += chunk if isinstance(chunk, bytes) else chunk.encode()
    assert resp.status_code == 200
    assert b"phoenix" in body
    assert captured["url"] == "http://127.0.0.1:6006/"
    await sup.aclose()


# ---------------------------------------------------------------------------
# Route-level: auth + 503 + embed cookie flow (through the real ASGI stack)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _noop_lifespan(_app):
    yield


def _client_with_state(phoenix_state, monkeypatch):
    """Return the shared host ``app`` wired for a route test.

    Uses ``monkeypatch`` so every mutation (the no-op lifespan, the app.state
    fields) is restored after the test. ``app`` is a process-wide singleton
    (``from server import app``); permanently swapping its lifespan_context here
    would leak a no-op lifespan into every later ``TestClient(app)`` in the same
    pytest session.
    """
    from server import app

    monkeypatch.setattr(app.router, "lifespan_context", _noop_lifespan)
    monkeypatch.setattr(app.state, "agent", None, raising=False)
    monkeypatch.setattr(app.state, "agent_manager", None, raising=False)
    monkeypatch.setattr(app.state, "startup_error", None, raising=False)
    monkeypatch.setattr(app.state, "phoenix", phoenix_state, raising=False)
    monkeypatch.setattr(app.state, "phoenix_disabled_reason", None, raising=False)
    return app


def test_phoenix_route_requires_auth(monkeypatch):
    monkeypatch.setenv("KESTREL_API_KEY", "test-key-123")
    app = _client_with_state(None, monkeypatch)
    with TestClient(app) as client:
        # No auth at all → 401 (never leaks whether Phoenix is up).
        r = client.get("/phoenix/")
    assert r.status_code == 401


def test_phoenix_route_503_when_disabled(monkeypatch):
    monkeypatch.setenv("KESTREL_API_KEY", "test-key-123")
    app = _client_with_state(None, monkeypatch)
    with TestClient(app) as client:
        r = client.get("/phoenix/", headers={"X-API-Key": "test-key-123"})
    assert r.status_code == 503
    assert r.json()["detail"] == "Phoenix not enabled"


def test_mint_endpoint_requires_auth(monkeypatch):
    monkeypatch.setenv("KESTREL_API_KEY", "test-key-123")
    app = _client_with_state(None, monkeypatch)
    with TestClient(app) as client:
        r = client.post("/api/host/phoenix/session")
    assert r.status_code == 401


@pytest.fixture
def restored_app_state():
    """Restore the shared host ``app``'s state keys after a real-lifespan test.

    The real lifespan writes dozens of ``app.state`` keys (``startup_error``,
    ``phoenix_disabled_reason``, the feature-router registries, ...). Left
    behind, they leak into every later test in the same process that mounts
    this ``app``: a stale ``startup_error`` turns its ``/health`` into a 503
    (#4297). The shared helper puts every key back as it was.
    """
    from server import app

    with shared_app_state.restored_app_state(app):
        yield app


def test_real_lifespan_never_spawns_phoenix_under_pytest(monkeypatch, restored_app_state):
    """End-to-end: the *real* host lifespan must not spawn a Phoenix subprocess
    while running under pytest, even when arize-phoenix looks installed.

    This is the guard that keeps ``pytest -q`` from launching (and then tearing
    down, SIGTERM→SIGKILL) a heavyweight Phoenix per ``TestClient`` startup.
    """
    monkeypatch.setenv("KESTREL_API_KEY", "test-key-123")
    # Make Phoenix look installed so only the pytest guard can stop a spawn.
    monkeypatch.setattr(ps, "phoenix_available", lambda: True)
    assert ps.should_supervise_phoenix() is False  # suppressed: we're in pytest

    # Trip on ANY subprocess spawn from the supervisor.
    def _tripwire(*_a, **_k):
        raise AssertionError("Phoenix subprocess spawned under pytest")

    monkeypatch.setattr(ps.subprocess, "Popen", _tripwire)

    from server import app

    # Use the REAL lifespan (do not swap in the no-op) so the guarded startup
    # path actually runs; ``restored_app_state`` puts app.state back afterwards.
    with TestClient(app) as client:
        r = client.get("/phoenix/", headers={"X-API-Key": "test-key-123"})
    # Phoenix was never supervised → the proxy reports it disabled.
    assert getattr(app.state, "phoenix", None) is None
    assert r.status_code == 503


def test_real_lifespan_does_not_autowire_otlp_before_storage_preflight(
    monkeypatch,
    restored_app_state,
):
    """A custody failure disables tracing before agents inherit an endpoint."""
    monkeypatch.setenv("KESTREL_API_KEY", "test-key-123")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.setattr(ps, "should_supervise_phoenix", lambda: True)

    def _deny_custody(_self):
        raise ps.PhoenixStorageError("test custody denial")

    monkeypatch.setattr(ps.PhoenixSupervisor, "prepare_storage", _deny_custody)
    from server import app

    with TestClient(app) as client:
        response = client.get(
            "/phoenix/", headers={"X-API-Key": "test-key-123"}
        )

    assert response.status_code == 503
    assert getattr(app.state, "phoenix", None) is None
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" not in os.environ


def test_mint_503_when_phoenix_unreachable(tmp_path, monkeypatch):
    """Health is reachability, not child liveness (#2589): a tracked supervisor
    whose Phoenix is not answering the port must mint 503, not 200 — this is the
    zombie split-brain the mint used to gate on."""
    monkeypatch.setenv("KESTREL_API_KEY", "test-key-123")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("phoenix still starting")

    # Supervisor is tracked and its process reports alive (running is True), but
    # the port is unreachable — the old `not supervisor.running` gate would mint.
    sup = _running_supervisor(
        tmp_path, root_path="/phoenix", transport=httpx.MockTransport(handler)
    )
    assert sup.running is True
    app = _client_with_state(sup, monkeypatch)

    with TestClient(app) as client:
        r = client.post(
            "/api/host/phoenix/session", headers={"X-API-Key": "test-key-123"}
        )
    assert r.status_code == 503


def test_mint_then_proxy_with_embed_cookie(tmp_path, monkeypatch):
    monkeypatch.setenv("KESTREL_API_KEY", "test-key-123")

    def handler(request: httpx.Request) -> httpx.Response:
        async def body():
            yield b"<html>phoenix-ui</html>"

        return httpx.Response(200, content=body())

    sup = _running_supervisor(
        tmp_path, root_path="/phoenix", transport=httpx.MockTransport(handler)
    )
    app = _client_with_state(sup, monkeypatch)

    with TestClient(app) as client:
        # Mint requires standard auth (API key here).
        minted = client.post(
            "/api/host/phoenix/session", headers={"X-API-Key": "test-key-123"}
        )
        assert minted.status_code == 200
        assert ps.EMBED_COOKIE_NAME in minted.cookies

        # Now the browser carries the embed cookie; NO api key header on the
        # iframe request. It must still be authorized (and proxied).
        client.headers.pop("X-API-Key", None)
        r = client.get("/phoenix/")
        assert r.status_code == 200
        assert b"phoenix-ui" in r.content


# ---------------------------------------------------------------------------
# Tracing status surfaced on /health/detailed (#2690)
# ---------------------------------------------------------------------------


def test_health_detailed_surfaces_tracing_disabled_reason(monkeypatch):
    """A supervision-setup failure records app.state.phoenix_disabled_reason,
    which the authenticated /health/detailed surfaces so an off boot is not
    silent (#2690)."""
    monkeypatch.setenv("KESTREL_API_KEY", "test-key-123")
    app = _client_with_state(None, monkeypatch)  # tracing disabled
    monkeypatch.setattr(
        app.state,
        "phoenix_disabled_reason",
        "private trace-store custody could not be established: legacy store live",
        raising=False,
    )
    with TestClient(app) as client:
        r = client.get("/health/detailed", headers={"X-API-Key": "test-key-123"})
    assert r.status_code == 200
    tracing = r.json()["tracing"]
    assert tracing["enabled"] is False
    assert tracing["reachable"] is False
    assert "custody could not be established" in tracing["disabled_reason"]


def test_health_detailed_reports_tracing_enabled_when_reachable(tmp_path, monkeypatch):
    """A tracked supervisor whose Phoenix answers the port reports
    enabled + reachable with no disabled reason (#2690)."""
    monkeypatch.setenv("KESTREL_API_KEY", "test-key-123")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200)

    sup = _running_supervisor(
        tmp_path, root_path="/phoenix", transport=httpx.MockTransport(handler)
    )
    app = _client_with_state(sup, monkeypatch)
    with TestClient(app) as client:
        r = client.get("/health/detailed", headers={"X-API-Key": "test-key-123"})
    assert r.status_code == 200
    tracing = r.json()["tracing"]
    assert tracing["enabled"] is True
    assert tracing["reachable"] is True
    assert tracing["disabled_reason"] is None


def test_health_detailed_clears_stale_reason_when_reachable(tmp_path, monkeypatch):
    """A disabled_reason left by a transient startup stall is cleared once
    Phoenix answers the port again — health reflects live state (#2690)."""
    monkeypatch.setenv("KESTREL_API_KEY", "test-key-123")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200)

    sup = _running_supervisor(
        tmp_path, root_path="/phoenix", transport=httpx.MockTransport(handler)
    )
    app = _client_with_state(sup, monkeypatch)
    monkeypatch.setattr(
        app.state,
        "phoenix_disabled_reason",
        "Phoenix did not become reachable within 180s",
        raising=False,
    )
    with TestClient(app) as client:
        r = client.get("/health/detailed", headers={"X-API-Key": "test-key-123"})
    assert r.status_code == 200
    tracing = r.json()["tracing"]
    assert tracing["reachable"] is True
    assert tracing["disabled_reason"] is None
    # app.state was actually reconciled, not just the response body.
    assert getattr(app.state, "phoenix_disabled_reason") is None


# ---------------------------------------------------------------------------
# Background startup failures are not silent in health (#2690)
# ---------------------------------------------------------------------------


def _fake_app_state():
    import types

    return types.SimpleNamespace(
        state=types.SimpleNamespace(phoenix=object(), phoenix_disabled_reason=None)
    )


@pytest.mark.asyncio
async def test_background_startup_surfaces_start_false(monkeypatch):
    """P3 (#2690): a terminal ``start() -> False`` (custody / port ownership /
    spawn failure) records a disabled reason so /health/detailed is not silent."""
    from kestrel_sovereign import server as srv

    app = _fake_app_state()

    class _Sup:
        last_refusal = "its ports or PID record are not clear: held by PID 7000"

        def start(self, *, wait_for_health=True):
            return False

    await srv._supervise_phoenix_startup(app, _Sup())

    assert app.state.phoenix_disabled_reason == (
        "supervised start refused: its ports or PID record are not clear: "
        "held by PID 7000"
    )
    # Supervisor reference retained so a slow child can recover / shutdown reaps it.
    assert app.state.phoenix is not None


@pytest.mark.asyncio
async def test_background_startup_surfaces_task_exception(monkeypatch):
    """P3 (#2690): an unexpected error in the background supervisor records a
    disabled reason rather than only logging a warning."""
    from kestrel_sovereign import server as srv

    app = _fake_app_state()

    class _Sup:
        def start(self, *, wait_for_health=True):
            raise RuntimeError("boom")

    await srv._supervise_phoenix_startup(app, _Sup())

    assert app.state.phoenix_disabled_reason is not None
    assert "boom" in app.state.phoenix_disabled_reason


@pytest.mark.asyncio
async def test_background_startup_surfaces_budget_expiry(monkeypatch):
    """P3 (#2690): when the retry budget expires without Phoenix ever becoming
    reachable, a disabled reason is recorded (was only a WARNING before)."""
    from kestrel_sovereign import server as srv

    monkeypatch.setattr(srv, "_PHOENIX_STARTUP_BUDGET_SECONDS", 0.0)
    app = _fake_app_state()

    class _Sup:
        def start(self, *, wait_for_health=True):
            return True

        @property
        def running(self):
            return True

        async def is_reachable(self, timeout=2.0):
            return False

        def ports_held_by_another(self):
            return {}  # a slow first boot, not a collision

    await srv._supervise_phoenix_startup(app, _Sup())

    assert app.state.phoenix_disabled_reason is not None
    assert "did not become reachable" in app.state.phoenix_disabled_reason


@pytest.mark.asyncio
async def test_background_startup_clears_reason_on_recovery(monkeypatch):
    """A slow Phoenix that becomes reachable within budget clears any earlier
    transient disabled reason (#2690)."""
    from kestrel_sovereign import server as srv

    import types

    app = types.SimpleNamespace(
        state=types.SimpleNamespace(
            phoenix=object(), phoenix_disabled_reason="stale from a prior stall"
        )
    )

    class _Sup:
        def start(self, *, wait_for_health=True):
            return True

        @property
        def running(self):
            return True

        async def is_reachable(self, timeout=2.0):
            return True

    await srv._supervise_phoenix_startup(app, _Sup())

    assert app.state.phoenix_disabled_reason is None
