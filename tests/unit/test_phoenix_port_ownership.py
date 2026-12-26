"""Regression tests for Phoenix port-ownership decisions.

The mocked harness exercises collision and ownership paths. It does not prove
exclusive ownership across check-to-use races or shared descriptors. The
real-lifespan cases require separate isolation review. One bind-probe case uses
a self-owned ephemeral socket.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import sys
import threading
import time
import types

import httpx
import pytest
from fastapi.testclient import TestClient

from kestrel_sovereign import phoenix_supervisor as ps
from kestrel_sovereign.multi_agent.process_manager import ProcessManager
from tests.shared import app_state as shared_app_state
from tests.shared.environment_guard import unset_environment
from tests.shared.phoenix_processes import LOOPBACK, install_phoenix_harness


class _Child:
    """A stand-in ``Popen`` for the child the supervisor spawns."""

    instances: list = []
    table = None
    pid = 4321

    def __init__(self, argv, **kwargs):
        self.signals: list = []
        self._alive = True
        _Child.instances.append(self)
        _Child.table.add(self.pid, started_at=float(self.pid))

    def exit(self):
        self._alive = False
        _Child.table.processes.pop(self.pid, None)

    def poll(self):
        return None if self._alive else 0

    def send_signal(self, sig):
        self.signals.append(sig)
        self.exit()

    def terminate(self):
        self.signals.append("terminate")
        self.exit()

    def kill(self):
        self.signals.append("kill")
        self.exit()

    def wait(self, timeout=None):
        return 0


@pytest.fixture(autouse=True)
def harness(monkeypatch):
    phoenix = install_phoenix_harness(monkeypatch)
    monkeypatch.setattr(_Child, "table", phoenix.table)
    _Child.instances.clear()
    monkeypatch.setattr(ps, "phoenix_enabled", lambda: True)
    monkeypatch.setattr(ps.subprocess, "Popen", _Child)
    return phoenix


def _supervisor(tmp_path, name="host-b", *, port=6006, grpc_port=4317):
    return ps.PhoenixSupervisor(
        working_dir=tmp_path / name, port=port, grpc_port=grpc_port
    )


def _write_record(sup, identity, *, birth_id=None):
    """Write the record a supervisor of this store writes for ``identity``."""
    fields = {
        "pid": identity.pid,
        "started_at": identity.started_at,
        "root": str(sup.working_dir),
        "port": sup.port,
        "grpc_port": sup.grpc_port,
    }
    birth = birth_id or identity.birth_id
    if birth:
        fields["birth_id"] = birth
    sup.working_dir.mkdir(parents=True, exist_ok=True)
    sup.pid_file.write_text(json.dumps(fields))


#: Where Phoenix binds gRPC itself: the IPv6 wildcard (17.7, 20.23).
_GRPC_WILDCARD = "::"


def _serve_both(harness, pid, *, port=6006, grpc_port=4317):
    """``pid`` holds both of a Phoenix child's listeners, as Phoenix binds them."""
    harness.serve(pid, [port])
    harness.serve(pid, [grpc_port], host=_GRPC_WILDCARD)


def _nothing_touched(harness):
    """No process was signalled by PID, and no held port was probed over HTTP."""
    assert harness.table.delivered == []
    assert harness.probed_ports == []


# ---------------------------------------------------------------------------
# Collisions: any holder of a configured port before this host spawns
# ---------------------------------------------------------------------------


def test_second_host_refuses_collector_on_its_http_port(tmp_path, harness):
    harness.table.add(7000)  # host A's Phoenix
    harness.serve(7000, [6006])
    harness.healthy_ports.add(6006)
    sup = _supervisor(tmp_path)

    with pytest.raises(ps.PhoenixOwnershipError) as refused:
        sup.reconcile_storage_conflict()
    message = str(refused.value)
    assert "held by PID 7000" in message
    assert "KESTREL_PHOENIX_PORT" in message
    assert "orphaned Phoenix" in message

    assert sup.start(wait_for_health=False) is False
    assert _Child.instances == []
    assert not sup.pid_file.exists()
    assert 7000 in harness.table.processes  # host A's collector untouched
    _nothing_touched(harness)


def test_second_host_refuses_collector_on_its_grpc_port(tmp_path, harness):
    harness.table.add(7001)
    harness.serve(7001, [4317])
    sup = _supervisor(tmp_path)

    assert sup.start(wait_for_health=False) is False
    with pytest.raises(ps.PhoenixOwnershipError, match=r"127\.0\.0\.1:4317 is held by PID 7001"):
        sup.reconcile_storage_conflict()
    assert _Child.instances == []
    _nothing_touched(harness)


def test_holder_hidden_from_the_listener_lookup_is_caught_by_the_bind_probe(
    tmp_path, harness,
):
    """Another user's listener the lookup cannot see still makes the port
    unbindable: refused, with no PID to name."""
    harness.hidden[6006] = 1
    sup = _supervisor(tmp_path)

    with pytest.raises(ps.PhoenixOwnershipError, match="cannot be identified"):
        sup.reconcile_storage_conflict()
    assert sup.start(wait_for_health=False) is False
    _nothing_touched(harness)


@pytest.fixture
def restored_app_state():
    from server import app

    with shared_app_state.restored_app_state(app):
        yield app


def test_real_lifespan_does_not_advertise_otlp_for_a_foreign_collector(
    monkeypatch, harness, restored_app_state,
):
    """A foreign collector refuses supervision, and no OTLP endpoint is ever
    set, so neither the host nor any agent it spawns exports to it."""
    monkeypatch.setenv("KESTREL_API_KEY", "test-key-123")
    unset_environment(
        monkeypatch,
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "KESTREL_OTEL_PROJECT",
        "KESTREL_PHOENIX_PORT",
        "KESTREL_PHOENIX_GRPC_PORT",
    )
    monkeypatch.setattr(ps, "should_supervise_phoenix", lambda: True)
    harness.table.add(7000)
    harness.serve(7000, [ps.DEFAULT_PHOENIX_PORT])
    harness.healthy_ports.add(ps.DEFAULT_PHOENIX_PORT)
    app = restored_app_state

    with TestClient(app) as client:
        response = client.get("/phoenix/", headers={"X-API-Key": "test-key-123"})

    assert response.status_code == 503
    assert getattr(app.state, "phoenix", None) is None
    assert "did not spawn" in app.state.phoenix_disabled_reason
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" not in os.environ
    assert "KESTREL_OTEL_PROJECT" not in os.environ
    assert _Child.instances == []
    _nothing_touched(harness)


# ---------------------------------------------------------------------------
# The PID record: stale records are discarded, possible orphans refused
# ---------------------------------------------------------------------------


def test_serving_orphan_is_refused_with_an_actionable_message(tmp_path, harness):
    recorded = harness.table.add(5150, started_at=77.0)
    harness.serve(5150, [6006])
    harness.healthy_ports.add(6006)
    sup = _supervisor(tmp_path)
    _write_record(sup, recorded)

    with pytest.raises(ps.PhoenixOwnershipError) as refused:
        sup.reconcile_storage_conflict()
    message = str(refused.value)
    assert "PID 5150" in message and "orphaned Phoenix" in message
    assert str(sup.pid_file) in message  # what to remove once it is stopped
    assert sup.start(wait_for_health=False) is False
    assert sup.pid_file.exists()
    assert _Child.instances == []
    _nothing_touched(harness)


def test_reused_pid_record_is_stale_and_discarded_without_signal(tmp_path, harness):
    recorded = harness.table.add(5150, started_at=77.0)
    harness.table.add(5150, started_at=999.0)  # exited; PID given to another
    sup = _supervisor(tmp_path)
    _write_record(sup, recorded)

    assert sup.start(wait_for_health=False) is True
    assert 5150 in harness.table.processes  # the unrelated process, untouched
    assert len(_Child.instances) == 1
    assert json.loads(sup.pid_file.read_text())["pid"] == 4321
    _nothing_touched(harness)


def test_pid_reused_within_the_start_tolerance_is_stale_by_birth_identity(
    tmp_path, harness,
):
    """A PID reused 10 ms after the recorded start passes the shared 0.05 s
    start-time rule; its kernel birth identity proves the record stale."""
    recorded = harness.table.add(5150, started_at=77.0)
    harness.table.add(5150, started_at=77.01)  # new lifetime, same PID

    status, _detail = ProcessManager.identify_recorded_process(5150, 77.0, "probe")
    assert status.name == "LIVE"  # the start-time rule alone is fooled

    sup = _supervisor(tmp_path)
    _write_record(sup, recorded)
    assert sup.start(wait_for_health=False) is True
    _nothing_touched(harness)


def test_without_birth_identity_a_pid_reused_within_tolerance_is_refused(
    tmp_path, harness,
):
    """Without a birth identity the same reuse cannot be told apart from the
    recorded child, so it is treated as a possible orphan: refused, never
    signalled."""
    harness.birth_supported = False
    recorded = harness.table.add(5150, started_at=77.0)
    harness.table.add(5150, started_at=77.01)
    sup = _supervisor(tmp_path)
    _write_record(sup, ps.ProcessIdentity(recorded.pid, recorded.started_at))

    assert sup.start(wait_for_health=False) is False
    assert _Child.instances == []
    _nothing_touched(harness)


def test_without_birth_identity_the_birth_path_is_never_taken(
    tmp_path, harness, monkeypatch,
):
    """Where the kernel provides no birth identity (Windows, a foreign PID
    namespace), the birth path, whose absence probe is ``os.kill(pid, 0)``
    (terminating on Windows), is never entered, even for a record that
    carries a ``birth_id``."""
    harness.birth_supported = False
    calls: list = []
    real_identify = ProcessManager.__dict__["identify_recorded_process"].__func__

    def recording_identify(*args, **kwargs):
        calls.append(kwargs.get("require_birth", False))
        return real_identify(*args, **kwargs)

    monkeypatch.setattr(
        ProcessManager, "identify_recorded_process", staticmethod(recording_identify)
    )
    recorded = harness.table.add(8080, started_at=80.0)
    sup = _supervisor(tmp_path)
    _write_record(sup, recorded)

    assert sup.start(wait_for_health=False) is False
    assert calls and not any(calls)
    _nothing_touched(harness)


def test_legacy_bare_record_naming_a_live_process_is_refused(tmp_path, harness):
    sup = _supervisor(tmp_path)
    sup.working_dir.mkdir(parents=True)
    sup.pid_file.write_text("5150")
    harness.table.add(5150, started_at=500.0)

    with pytest.raises(ps.PhoenixOwnershipError, match="no instance identity"):
        sup.reconcile_storage_conflict()
    assert sup.start(wait_for_health=False) is False
    assert sup.pid_file.read_text() == "5150"  # evidence kept
    assert _Child.instances == []
    _nothing_touched(harness)


def test_legacy_bare_record_naming_a_dead_pid_is_discarded(tmp_path, harness):
    sup = _supervisor(tmp_path)
    sup.working_dir.mkdir(parents=True)
    sup.pid_file.write_text("5150")

    assert sup.start(wait_for_health=False) is True
    assert json.loads(sup.pid_file.read_text())["pid"] == 4321
    _nothing_touched(harness)


def test_uninspectable_recorded_pid_is_refused(tmp_path, harness):
    recorded = harness.table.add(5150, started_at=77.0)
    harness.table.uninspectable.add(5150)
    sup = _supervisor(tmp_path)
    _write_record(sup, recorded)

    assert sup.start(wait_for_health=False) is False
    assert sup.pid_file.exists()
    assert _Child.instances == []
    _nothing_touched(harness)


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("", id="empty"),
        pytest.param("not-a-pid", id="not-a-pid"),
        pytest.param("0", id="pid-zero"),
        pytest.param("9" * 5000, id="oversized"),
        pytest.param('{"pid": true, "started_at": 1.0, "root": "x"}', id="bool-pid"),
        pytest.param('{"pid": 5, "started_at": null, "root": "x"}', id="null-start"),
        pytest.param('{"pid": 5, "started_at": 1.0}', id="no-root"),
        pytest.param(
            '{"pid": 5, "started_at": 1.0, "root": "x", "birth_id": "plan9:1"}',
            id="foreign-birth-id",
        ),
    ],
)
def test_malformed_record_fails_closed_and_is_kept(tmp_path, harness, content):
    sup = _supervisor(tmp_path)
    sup.working_dir.mkdir(parents=True)
    sup.pid_file.write_text(content)

    with pytest.raises(ps.PhoenixOwnershipError, match="malformed"):
        sup.reconcile_storage_conflict()
    assert sup.start(wait_for_health=False) is False
    assert sup.pid_file.read_text() == content
    assert _Child.instances == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX O_NOFOLLOW contract")
def test_symlinked_record_is_refused_without_reading_the_target(tmp_path, harness):
    sup = _supervisor(tmp_path)
    sup.working_dir.mkdir(parents=True)
    target = tmp_path / "planted"
    target.write_text("4242")
    sup.pid_file.symlink_to(target)

    with pytest.raises(ps.PhoenixOwnershipError):
        sup.reconcile_storage_conflict()
    assert target.read_text() == "4242"
    _nothing_touched(harness)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs POSIX FIFOs")
def test_fifo_at_the_record_path_is_refused_without_blocking(tmp_path, harness):
    """A FIFO there must not hang the boot waiting for a writer."""
    sup = _supervisor(tmp_path)
    sup.working_dir.mkdir(parents=True)
    os.mkfifo(sup.pid_file)
    outcome: list = []

    def reconcile():
        try:
            sup.reconcile_storage_conflict()
        except ps.PhoenixOwnershipError as exc:
            outcome.append(exc)

    worker = threading.Thread(target=reconcile, daemon=True)
    worker.start()
    worker.join(timeout=5)
    blocked = worker.is_alive()
    if blocked:
        # Release the blocked open so the thread does not outlive the test.
        os.close(os.open(sup.pid_file, os.O_WRONLY | os.O_NONBLOCK))
        worker.join(timeout=5)
    assert not blocked, "opening a FIFO record blocked the reconcile"
    assert len(outcome) == 1 and "not a single-link regular file" in str(outcome[0])
    _nothing_touched(harness)


def test_child_whose_birth_identity_cannot_be_read_is_discarded(
    tmp_path, harness, monkeypatch,
):
    """Birth identities are supported, but the new child's cannot be read: it
    is stopped through its own handle and no record is written."""

    class _OpaqueChild(_Child):
        def __init__(self, argv, **kwargs):
            super().__init__(argv, **kwargs)
            _Child.table.uninspectable.add(self.pid)

    monkeypatch.setattr(ps.subprocess, "Popen", _OpaqueChild)
    sup = _supervisor(tmp_path)

    assert sup.start(wait_for_health=False) is False
    assert _Child.instances[-1].signals == ["terminate"]
    assert not sup.pid_file.exists()
    assert sup.process is None
    assert harness.table.delivered == []


def test_without_birth_identity_the_spawned_child_is_supervised_by_handle(
    tmp_path, harness,
):
    harness.birth_supported = False
    sup = _supervisor(tmp_path)

    assert sup.start(wait_for_health=False) is True
    assert "birth_id" not in json.loads(sup.pid_file.read_text())
    _serve_both(harness, 4321)
    assert sup.owns_collector() is True  # the unreaped Popen handle proves it

    sup.stop()
    assert _Child.instances[-1].signals  # stopped through its own handle
    assert harness.table.delivered == []
    assert not sup.pid_file.exists()


# ---------------------------------------------------------------------------
# Shutdown: only the spawned child, only through its handle
# ---------------------------------------------------------------------------


def test_stop_after_spawned_child_exited_signals_nothing(tmp_path, harness):
    sup = _supervisor(tmp_path)
    assert sup.start(wait_for_health=False) is True
    child = _Child.instances[-1]
    child.exit()

    sup.stop()
    assert child.signals == []
    assert not sup.pid_file.exists()
    _nothing_touched(harness)


def test_stop_stops_spawned_child_through_its_own_handle(tmp_path, harness):
    sup = _supervisor(tmp_path)
    assert sup.start(wait_for_health=False) is True
    child = _Child.instances[-1]

    sup.stop()
    assert child.signals  # signalled via Popen, never by PID lookup
    assert not sup.pid_file.exists()
    _nothing_touched(harness)


def test_stop_never_removes_a_record_it_did_not_write(tmp_path, harness):
    sup = _supervisor(tmp_path)
    _write_record(sup, ps.ProcessIdentity(31337, 3.0, "linux:31337"))

    sup.stop()
    assert json.loads(sup.pid_file.read_text())["pid"] == 31337
    _nothing_touched(harness)


def test_stop_leaves_a_record_another_host_wrote_over_its_own(tmp_path, harness):
    """Two hosts on one store: the loser of the spawn window keeps its hands off."""
    sup = _supervisor(tmp_path)
    assert sup.start(wait_for_health=False) is True
    winner = harness.table.add(5150, started_at=500.0)
    _write_record(sup, winner)  # a second host on this store replaced it

    sup.stop()
    assert json.loads(sup.pid_file.read_text())["pid"] == 5150
    assert 5150 in harness.table.processes
    _nothing_touched(harness)


def test_a_record_replaced_while_being_discarded_refuses_the_spawn(
    tmp_path, harness, monkeypatch,
):
    """A stale record is deleted only while it is still the stale one.

    The record is judged twice: by the pre-storage gate, then by the discard
    path just before it deletes. The replacement lands after the second
    judgement, so the only thing that can stop the spawn is the discard
    re-reading the record and finding another host's entry in its place."""
    sup = _supervisor(tmp_path)
    _write_record(sup, ps.ProcessIdentity(31337, 3.0, "linux:31337"))  # gone
    fresh = harness.table.add(5150, started_at=500.0)
    judge = ps.PhoenixSupervisor._check_recorded_child
    judged: list[int] = []

    def judge_then_another_host_writes(self, record):
        judge(self, record)
        judged.append(record.pid)
        if len(judged) == 2:
            _write_record(self, fresh)

    monkeypatch.setattr(
        ps.PhoenixSupervisor, "_check_recorded_child", judge_then_another_host_writes
    )
    assert sup.start(wait_for_health=False) is False
    assert judged == [31337, 31337]
    assert "changed while its stale entry was being discarded" in sup.last_refusal
    assert json.loads(sup.pid_file.read_text())["pid"] == 5150
    assert _Child.instances == []
    _nothing_touched(harness)


def test_a_live_peers_record_is_refused_and_left_exactly_as_written(
    tmp_path, harness,
):
    """Another host on this store has just recorded its child, which has not
    bound yet: both ports are free, yet this host refuses, signals nothing
    and never deletes or rewrites that record, even at its own shutdown."""
    peer = harness.table.add(6060, started_at=606.0)
    sup = _supervisor(tmp_path)
    _write_record(sup, peer)
    written = sup.pid_file.read_bytes()

    assert sup.start(wait_for_health=False) is False
    assert "PID 6060" in sup.last_refusal and "live peer" in sup.last_refusal
    sup.stop()
    assert sup.pid_file.read_bytes() == written
    assert 6060 in harness.table.processes
    assert _Child.instances == []
    _nothing_touched(harness)


@pytest.mark.parametrize("operator_removed_record", [True, False])
def test_after_a_confirmed_orphan_is_stopped_the_next_start_is_clean(
    tmp_path, harness, operator_removed_record,
):
    """Recovery after a hard kill, as the refusal message describes it: the
    operator stops the confirmed orphan themselves and frees both ports; the
    record is then either removed by them or found stale. Kestrel never
    signalled the orphan."""
    orphan = harness.table.add(5150, started_at=77.0)
    _serve_both(harness, 5150)
    sup = _supervisor(tmp_path)
    _write_record(sup, orphan)
    assert sup.start(wait_for_health=False) is False
    assert harness.table.delivered == []

    del harness.table.processes[5150]  # stopped by the operator, ports free
    if operator_removed_record:
        sup.pid_file.unlink()

    assert sup.start(wait_for_health=False) is True
    assert sup.last_refusal is None
    assert json.loads(sup.pid_file.read_text())["pid"] == _Child.pid
    sup.stop()
    _nothing_touched(harness)


def test_refused_start_keeps_orphan_evidence_through_shutdown(tmp_path, harness):
    recorded = harness.table.add(5150, started_at=500.0)
    sup = _supervisor(tmp_path)
    _write_record(sup, recorded)

    assert sup.start(wait_for_health=False) is False
    sup.stop()
    assert json.loads(sup.pid_file.read_text())["pid"] == 5150
    assert 5150 in harness.table.processes
    _nothing_touched(harness)


# ---------------------------------------------------------------------------
# Queries after startup: proxy, reachability, health wait
# ---------------------------------------------------------------------------


def _request(path="/phoenix/"):
    from starlette.requests import Request

    async def receive():
        return {"type": "http.request", "body": b""}

    scope = {"type": "http", "method": "GET", "path": path, "query_string": b"", "headers": []}
    return Request(scope, receive)


def _spawned_with_upstream(tmp_path, *, listening):
    contacted: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        contacted.append(str(request.url))
        return httpx.Response(200, content=b"<html>some phoenix</html>")

    sup = _supervisor(tmp_path)
    sup.process = _Child(["stub"])
    entry = _Child.table.processes[sup.process.pid]
    sup._spawned_identity = ps.ProcessIdentity(
        sup.process.pid, entry.started_at, entry.birth_id
    )
    if listening:
        entry.listening.update({(LOOPBACK, 6006), (_GRPC_WILDCARD, 4317)})
    sup._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=False
    )
    return sup, contacted


@pytest.mark.asyncio
async def test_proxy_refuses_when_its_child_does_not_hold_the_port(tmp_path):
    """The child is alive but does not listen on the port (for example another
    process bound it first): nothing is forwarded."""
    sup, contacted = _spawned_with_upstream(tmp_path, listening=False)

    response = await ps.proxy_to_phoenix(_request(), sup, "")
    assert response.status_code == 503
    assert json.loads(response.body)["detail"] == "Phoenix not served by this host"
    assert contacted == []
    await sup.aclose()


@pytest.mark.asyncio
async def test_proxy_refuses_after_its_own_child_exited(tmp_path):
    sup, contacted = _spawned_with_upstream(tmp_path, listening=True)
    sup.process.exit()

    response = await ps.proxy_to_phoenix(_request(), sup, "")
    assert response.status_code == 503
    assert contacted == []
    await sup.aclose()


@pytest.mark.asyncio
async def test_proxy_forwards_while_its_own_child_holds_the_port(tmp_path):
    sup, contacted = _spawned_with_upstream(tmp_path, listening=True)

    response = await ps.proxy_to_phoenix(_request(), sup, "")
    assert response.status_code == 200
    assert contacted == ["http://127.0.0.1:6006/"]
    await sup.aclose()


@pytest.mark.asyncio
async def test_is_reachable_is_false_without_contact_when_not_held(tmp_path):
    sup, contacted = _spawned_with_upstream(tmp_path, listening=False)

    assert await sup.is_reachable() is False
    assert contacted == []
    await sup.aclose()


def test_wait_for_health_ignores_an_answer_from_another_holder(tmp_path, harness):
    sup, _contacted = _spawned_with_upstream(tmp_path, listening=False)
    harness.healthy_ports.add(6006)  # something answers HTTP on the port

    assert sup.wait_for_health(timeout=0.1) is False
    assert harness.probed_ports == []


def test_ownership_verdict_is_reused_briefly_then_rechecked(tmp_path, harness, monkeypatch):
    sup, _contacted = _spawned_with_upstream(tmp_path, listening=True)
    calls: list = []
    original = harness.table.listen_addresses_with_descendants

    def counting(pid):
        calls.append(pid)
        return original(pid)

    monkeypatch.setattr(harness.table, "listen_addresses_with_descendants", counting)

    assert sup.owns_collector() is True
    assert sup.owns_collector() is True
    assert calls == [sup.process.pid]
    harness.table.processes[sup.process.pid].listening.clear()
    identity, checked_at, verdict = sup._ownership_verdict
    sup._ownership_verdict = (
        identity, checked_at - ps._OWNERSHIP_CACHE_SECONDS - 0.01, verdict
    )
    assert sup.owns_collector() is False
    assert calls == [sup.process.pid, sup.process.pid]


@pytest.mark.asyncio
async def test_child_exit_then_takeover_is_not_queried_or_signalled(tmp_path, harness):
    """The child exits after startup and another collector takes the port. The
    exit is seen on the next check (no cache window), and the newcomer is
    neither proxied to nor signalled at shutdown. No exporter holds the
    endpoint, because none is ever set automatically (rv-4668-1)."""
    sup = _supervisor(tmp_path)
    assert sup.start(wait_for_health=False) is True
    child = _Child.instances[-1]
    _serve_both(harness, child.pid)
    contacted: list = []
    sup._client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: contacted.append(str(request.url)) or httpx.Response(200)
        ),
        follow_redirects=False,
    )
    assert sup.owns_collector() is True

    child.exit()
    harness.table.add(7000)
    _serve_both(harness, 7000)
    harness.healthy_ports.add(6006)

    assert sup.owns_collector() is False
    assert (await ps.proxy_to_phoenix(_request(), sup, "")).status_code == 503
    assert await sup.is_reachable() is False
    sup.stop()
    assert contacted == []
    assert child.signals == []
    assert 7000 in harness.table.processes
    assert not sup.pid_file.exists()
    _nothing_touched(harness)
    await sup.aclose()


# ---------------------------------------------------------------------------
# No export to this host's collector: a lost startup race reaches nobody (rv-4668-1)
# ---------------------------------------------------------------------------


class _RaceChild(_Child):
    """A child whose ports another host may take after this host's gate passed.

    It is constructed only once the collision gate has found both ports free,
    which is the barrier: host A is paused before its child binds, host B
    (PID 7000) binds first, then A is released into one ``outcome``:

    - ``exiting``: B holds both ports; A's child cannot bind and exits.
    - ``lingering``: B holds both ports; A's child stays up, bound to neither.
    - ``split``: B holds only gRPC; A's child binds HTTP and stays up.
    - ``owned``: the control; nobody interferes and A's child binds both.
    """

    outcome = "owned"
    harness = None

    def __init__(self, argv, **kwargs):
        super().__init__(argv, **kwargs)
        self._polls = 0
        harness = type(self).harness
        harness.healthy_ports.add(6006)  # whoever holds HTTP answers a probe
        if self.outcome == "owned":
            _serve_both(harness, self.pid)
            return
        harness.table.add(7000)
        if self.outcome == "split":
            harness.serve(7000, [4317], host=_GRPC_WILDCARD)
            harness.serve(self.pid, [6006])
        else:
            _serve_both(harness, 7000)

    def poll(self):
        self._polls += 1
        if self.outcome == "exiting" and self._polls >= 2 and self._alive:
            self.exit()
        return super().poll()


@pytest.fixture
def telemetry_state():
    """The process tracer state, reset around the test."""
    from kestrel_sovereign import telemetry

    telemetry._reset_tracer_for_tests()
    yield telemetry
    telemetry._reset_tracer_for_tests()


def _assert_nothing_exports(telemetry):
    """No OTLP endpoint for the host or for any agent spawned now, and the
    host's own tracer, built from this environment, has no exporter."""
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" not in os.environ
    assert "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT" not in os.environ
    telemetry._reset_tracer_for_tests()
    assert telemetry.llm_tracing_enabled() is False


def _recording_upstream(monkeypatch):
    """Every request the supervisor's HTTP client sends, answered 200."""
    contacted: list = []
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: contacted.append(str(request.url))
            or httpx.Response(200, content=b"<html>phoenix</html>")
        ),
        follow_redirects=False,
    )
    monkeypatch.setattr(ps.PhoenixSupervisor, "_proxy_client", lambda self: client)
    return contacted, client


async def _race(setup_env, harness, monkeypatch, outcome):
    from kestrel_sovereign import server

    monkeypatch.setattr(ps, "should_supervise_phoenix", lambda: True)
    monkeypatch.setattr(_RaceChild, "outcome", outcome)
    monkeypatch.setattr(_RaceChild, "harness", harness)
    monkeypatch.setattr(ps.subprocess, "Popen", _RaceChild)
    monkeypatch.setattr(server, "_PHOENIX_STARTUP_BUDGET_SECONDS", 0.2)
    monkeypatch.setattr(server, "_PHOENIX_STARTUP_POLL_SECONDS", 0.02)
    return server


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "reason"),
    [
        (
            "exiting",
            "supervised restart refused: its ports or PID record are not "
            "clear: Phoenix port 127.0.0.1:6006 is held by PID 7000",
        ),
        ("lingering", "(port 4317 by PID 7000; port 6006 by PID 7000)"),
        ("split", "(port 4317 by PID 7000)"),
    ],
)
async def test_a_lost_startup_race_sends_the_winner_nothing(
    setup_env, harness, monkeypatch, telemetry_state, outcome, reason,
):
    """Host B wins A's ports (or only gRPC) while A's child is starting. The
    host, the agents it starts at boot and those it starts later have no
    endpoint at all, so none of A's spans can reach B; A refuses, names B,
    serves 503 and signals nothing."""
    server = await _race(setup_env, harness, monkeypatch, outcome)
    contacted, client = _recording_upstream(monkeypatch)

    await server._start_phoenix_supervision(setup_env)
    _assert_nothing_exports(telemetry_state)  # the host and its boot agents
    await setup_env.state.phoenix_task
    _assert_nothing_exports(telemetry_state)  # agents started from now on

    sup = setup_env.state.phoenix
    assert reason in setup_env.state.phoenix_disabled_reason
    assert sup.owns_collector() is False
    assert (await ps.proxy_to_phoenix(_request(), sup, "")).status_code == 503
    tracing = await server._phoenix_tracing_status(setup_env)
    assert tracing["reachable"] is False
    assert tracing["disabled_reason"] == setup_env.state.phoenix_disabled_reason
    assert tracing["otlp_export"].startswith("off")
    assert len(_Child.instances) == 1  # no second child into the held ports
    sup.stop()
    assert contacted == []
    assert 7000 in harness.table.processes
    _nothing_touched(harness)
    await client.aclose()


@pytest.mark.asyncio
async def test_an_owned_start_is_served_and_still_exports_nothing(
    setup_env, harness, monkeypatch, telemetry_state,
):
    """The control: A's child holds both ports, so /phoenix is served and
    health is clear, yet no endpoint is set and no exporter starts."""
    server = await _race(setup_env, harness, monkeypatch, "owned")
    contacted, client = _recording_upstream(monkeypatch)

    await server._start_phoenix_supervision(setup_env)
    _assert_nothing_exports(telemetry_state)
    await setup_env.state.phoenix_task
    _assert_nothing_exports(telemetry_state)

    sup = setup_env.state.phoenix
    assert setup_env.state.phoenix_disabled_reason is None
    assert sup.owns_collector() is True
    assert (await ps.proxy_to_phoenix(_request(), sup, "")).status_code == 200
    tracing = await server._phoenix_tracing_status(setup_env)
    assert tracing["reachable"] is True
    assert tracing["otlp_export"].startswith("off")
    assert contacted and all(url.startswith("http://127.0.0.1:6006/") for url in contacted)
    sup.stop()
    assert _Child.instances[-1].signals  # stopped through its own handle
    _nothing_touched(harness)
    await client.aclose()


@pytest.mark.asyncio
async def test_an_operator_endpoint_is_kept_and_reported_without_its_url(
    setup_env, harness, monkeypatch,
):
    """An endpoint the operator set is theirs: kept as set, reported only as
    configured on /health/detailed."""
    endpoint = "http://collector.internal:4318"
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", endpoint)
    server = await _race(setup_env, harness, monkeypatch, "owned")
    _contacted, client = _recording_upstream(monkeypatch)

    await server._start_phoenix_supervision(setup_env)
    await setup_env.state.phoenix_task

    assert os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] == endpoint
    tracing = await server._phoenix_tracing_status(setup_env)
    assert tracing["otlp_export"] == "operator-configured"
    assert endpoint not in json.dumps(tracing)
    setup_env.state.phoenix.stop()
    await client.aclose()


@pytest.mark.asyncio
async def test_an_endpoint_an_older_host_set_is_withheld_and_reported(
    setup_env, harness, monkeypatch, telemetry_state,
):
    """Older hosts set ``OTEL_EXPORTER_OTLP_ENDPOINT`` to their own collector
    in their own environment, and a coordinator restart hands that
    environment to this host. It is withheld before Phoenix setup, so neither
    the host nor any agent it starts exports to the port, and health says why
    without showing the URL."""
    inherited = "http://127.0.0.1:6006"  # what the older host set
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", inherited)
    server = await _race(setup_env, harness, monkeypatch, "owned")
    _contacted, client = _recording_upstream(monkeypatch)

    await server._start_phoenix_supervision(setup_env)
    _assert_nothing_exports(telemetry_state)  # the host and its boot agents
    await setup_env.state.phoenix_task
    _assert_nothing_exports(telemetry_state)  # agents started from now on

    assert setup_env.state.phoenix_withheld_endpoint == ("OTEL_EXPORTER_OTLP_ENDPOINT",)
    tracing = await server._phoenix_tracing_status(setup_env)
    assert tracing["otlp_export"] == (
        "off: withheld an endpoint naming this host's own Phoenix ports (#4668)"
    )
    assert inherited not in json.dumps(tracing)
    setup_env.state.phoenix.stop()
    await client.aclose()


@pytest.mark.asyncio
async def test_the_endpoint_is_withheld_even_when_phoenix_is_not_supervised(
    setup_env, harness, monkeypatch, telemetry_state,
):
    """Another host's Phoenix may hold the port this host would have used, so
    the endpoint is withheld whether or not this host supervises Phoenix."""
    from kestrel_sovereign import server

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://localhost:6006/v1/traces")

    await server._start_phoenix_supervision(setup_env)  # pytest: not supervised

    assert setup_env.state.phoenix is None
    assert setup_env.state.phoenix_withheld_endpoint == (
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    )
    _assert_nothing_exports(telemetry_state)


def test_no_endpoint_means_no_exporter_even_with_tracing_forced_on(
    monkeypatch, telemetry_state,
):
    """No SDK default selects a local collector: without an endpoint, forcing
    tracing on still builds no exporter."""
    sdk_tracing = pytest.importorskip("kestrel_sdk.tracing")
    unset_environment(
        monkeypatch, "OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"
    )
    monkeypatch.setenv("KESTREL_TRACING_ENABLED", "1")

    assert sdk_tracing.configure(service_name="kestrel-4668-test").enabled is False
    assert telemetry_state.llm_tracing_enabled() is False
    assert telemetry_state.otlp_endpoint_configured() is False


_OTLP_VARIABLES = ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")


@pytest.mark.parametrize("variable", _OTLP_VARIABLES)
@pytest.mark.parametrize(
    "endpoint",
    [
        "http://127.0.0.1:6006",  # what older hosts set automatically
        "http://localhost:6006/",
        "https://LOCALHOST:6006/v1/traces",
        "http://127.0.0.2:6006",
        "http://[::1]:4317",
        "http://0.0.0.0:4317",
        "http://[::]:6006",
        "http://[::ffff:127.0.0.1]:6006",
    ],
)
def test_an_endpoint_naming_this_hosts_phoenix_ports_is_withheld(
    monkeypatch, caplog, variable, endpoint,
):
    unset_environment(monkeypatch, "KESTREL_PHOENIX_PORT", "KESTREL_PHOENIX_GRPC_PORT")
    env = {variable: endpoint, "PATH": "/usr/bin"}

    with caplog.at_level(logging.WARNING, logger=ps.__name__):
        assert ps.withhold_own_collector_endpoint(env) == (variable,)

    assert env == {"PATH": "/usr/bin"}
    assert variable in caplog.text
    assert endpoint not in caplog.text  # the value is never logged


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://collector.internal:4318",
        "http://127.0.0.1:4318",  # this machine, another port
        "http://10.0.0.5:6006",  # another machine, the same port
        "http://127.0.0.1",  # port 80
        "http://127.0.0.1:notaport",
        "not a url",
    ],
)
def test_an_endpoint_naming_another_collector_is_kept(monkeypatch, endpoint):
    unset_environment(monkeypatch, "KESTREL_PHOENIX_PORT", "KESTREL_PHOENIX_GRPC_PORT")
    env = {name: endpoint for name in _OTLP_VARIABLES}

    assert ps.withhold_own_collector_endpoint(env) == ()
    assert env == {name: endpoint for name in _OTLP_VARIABLES}


def test_own_ports_are_read_from_the_environment_being_built(monkeypatch):
    """A child's environment is judged by the ports in it, not this process's."""
    monkeypatch.setenv("KESTREL_PHOENIX_PORT", "6006")
    monkeypatch.setenv("KESTREL_PHOENIX_GRPC_PORT", "4317")
    env = {
        "KESTREL_PHOENIX_PORT": "6206",
        "KESTREL_PHOENIX_GRPC_PORT": "4517",
        "OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:6006",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://127.0.0.1:4517/v1/traces",
    }

    assert ps.withhold_own_collector_endpoint(env) == ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",)
    assert env["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://127.0.0.1:6006"


def test_the_launcher_withholds_an_own_collector_endpoint_from_every_child(
    tmp_path, monkeypatch,
):
    """The restart CLI starts the host, and the host starts its agents,
    through one environment builder. An own-collector endpoint inherited from
    an older host, or written in ``.env``, reaches neither; an endpoint naming
    another collector does."""
    from kestrel_sovereign import paths

    unset_environment(
        monkeypatch, "KESTREL_PHOENIX_PORT", "KESTREL_PHOENIX_GRPC_PORT", *_OTLP_VARIABLES
    )
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:6006")
    env_file = tmp_path / ".env"
    env_file.write_text("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:4317\n")

    for built in (paths.spawned_agent_env(tmp_path), ProcessManager(tmp_path)._load_env()):
        assert not set(_OTLP_VARIABLES) & set(built)
    assert os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://127.0.0.1:6006"  # a copy

    env_file.write_text("OTEL_EXPORTER_OTLP_ENDPOINT=http://collector.internal:4318\n")
    built = ProcessManager(tmp_path)._load_env()
    assert built["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://collector.internal:4318"


# ---------------------------------------------------------------------------
# Separate ports: two hosts on one machine
# ---------------------------------------------------------------------------


def test_hosts_on_separate_ports_do_not_see_each_other(tmp_path, harness):
    host_a = harness.table.add(1111, started_at=11.0)
    harness.serve(1111, [6106, 4417])
    harness.healthy_ports.add(6106)
    host_b = _supervisor(tmp_path, "host-b", port=6206, grpc_port=4517)

    assert host_b.start(wait_for_health=False) is True
    assert set(harness.listener_queries) == {6206, 4517}
    assert len(_Child.instances) == 1
    record = json.loads(host_b.pid_file.read_text())
    assert (record["port"], record["grpc_port"]) == (6206, 4517)
    assert harness.table.processes[1111].birth_id == host_a.birth_id  # untouched
    _nothing_touched(harness)


def test_port_settings_drive_proxy_target_and_child(tmp_path, monkeypatch):
    monkeypatch.setenv("KESTREL_PHOENIX_PORT", "6206")
    monkeypatch.setenv("KESTREL_PHOENIX_GRPC_PORT", "4517")
    sup = ps.PhoenixSupervisor(working_dir=tmp_path / "host-b")

    assert sup.upstream_url("v1/traces") == "http://127.0.0.1:6206/v1/traces"
    child_env = sup.build_env(base_env={})
    assert (child_env["PHOENIX_PORT"], child_env["PHOENIX_GRPC_PORT"]) == ("6206", "4517")
    assert sup._ports() == (6206, 4517)


# ---------------------------------------------------------------------------
# The real psutil primitives (psutil itself faked)
# ---------------------------------------------------------------------------


class _FakePsutilProcess:
    """One fake ``psutil.Process``; ``registry`` maps PID -> attributes."""

    registry: dict = {}

    def __init__(self, pid):
        entry = self.registry.get(pid)
        if entry is None:
            raise ps.psutil.NoSuchProcess(pid)
        if entry.get("denied"):
            raise ps.psutil.AccessDenied(pid)
        self.pid = pid
        self._entry = entry

    def children(self, recursive=False):
        return [_FakePsutilProcess(child) for child in self._entry.get("children", ())]

    def net_connections(self, kind="inet"):
        return [
            types.SimpleNamespace(
                status=status, laddr=types.SimpleNamespace(ip=ip, port=port)
            )
            for status, ip, port in self._entry.get("sockets", ())
        ]


@pytest.fixture
def psutil_registry(monkeypatch):
    _FakePsutilProcess.registry = {}
    monkeypatch.setattr(ps.psutil, "Process", _FakePsutilProcess)
    return _FakePsutilProcess.registry


def test_psutil_primitives_read_listen_sockets_and_descendants(psutil_registry):
    table = ps.ProcessTable()
    listen = ps.psutil.CONN_LISTEN
    psutil_registry[30] = {"sockets": [(listen, "0.0.0.0", 6006), ("ESTABLISHED", LOOPBACK, 7)]}
    psutil_registry[33] = {"children": [34]}
    psutil_registry[34] = {"sockets": [(listen, LOOPBACK, 6006)]}
    psutil_registry[35] = {"denied": True}

    assert table._listen_addresses(30) == frozenset({("0.0.0.0", 6006)})
    assert table._listen_addresses(99) == frozenset()
    assert table._descendants(33) == [34]
    assert (LOOPBACK, 6006) not in table.listen_addresses_with_descendants(30)
    assert table.listen_addresses_with_descendants(33) == frozenset(
        {(LOOPBACK, 6006)}
    )  # via a descendant
    assert table.with_descendants(33) == frozenset({33, 34})
    with pytest.raises(ps.ProcessInspectionError):
        table._listen_addresses(35)


# ---------------------------------------------------------------------------
# The bind probe (one real, ephemeral, test-owned loopback socket)
# ---------------------------------------------------------------------------


def test_port_in_use_detects_a_listener_without_connecting():
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        holder.bind((LOOPBACK, 0))
        holder.listen(1)
        port = holder.getsockname()[1]
        holder.settimeout(0)
        assert ps.port_in_use(LOOPBACK, port) is True
        with pytest.raises(BlockingIOError):
            holder.accept()  # the probe never connected
    finally:
        holder.close()
    assert ps.port_in_use(LOOPBACK, port) is False


class _ProbeSocket:
    """A fake socket for ``port_in_use``: records binds; never listens."""

    refused: set = set()
    binds: list = []
    options: list = []

    def __init__(self, family, kind):
        assert family == socket.AF_INET and kind == socket.SOCK_STREAM

    def setsockopt(self, level, option, value):
        _ProbeSocket.options.append(option)

    def bind(self, address):
        _ProbeSocket.binds.append(address[0])
        if address[0] in _ProbeSocket.refused:
            raise OSError(48, "Address already in use")

    def listen(self, *args):
        raise AssertionError("the probe must never listen")

    def connect(self, *args):
        raise AssertionError("the probe must never connect")

    def close(self):
        pass


@pytest.mark.parametrize(
    "refused, in_use, probed",
    [
        # An exact loopback holder: the first bind fails.
        ({LOOPBACK}, True, [LOOPBACK]),
        # A wildcard holder that BSD-derived kernels let coexist with a
        # loopback bind under SO_REUSEADDR: only the wildcard bind fails.
        ({"0.0.0.0"}, True, [LOOPBACK, "0.0.0.0"]),
        # Nothing holds the port on either address.
        (set(), False, [LOOPBACK, "0.0.0.0"]),
    ],
)
def test_port_in_use_probes_loopback_then_wildcard(monkeypatch, refused, in_use, probed):
    monkeypatch.setattr(_ProbeSocket, "refused", refused)
    monkeypatch.setattr(_ProbeSocket, "binds", [])
    monkeypatch.setattr(_ProbeSocket, "options", [])
    monkeypatch.setattr(ps.socket, "socket", _ProbeSocket)

    assert ps.port_in_use(LOOPBACK, 6006) is in_use
    assert _ProbeSocket.binds == probed
    expected = socket.SO_EXCLUSIVEADDRUSE if sys.platform == "win32" else socket.SO_REUSEADDR
    assert set(_ProbeSocket.options) == {expected}


def test_port_in_use_fails_closed_on_any_bind_error(monkeypatch):
    class _Denied(_ProbeSocket):
        def bind(self, address):
            raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(ps.socket, "socket", _Denied)
    assert ps.port_in_use(LOOPBACK, 6006) is True


# ---------------------------------------------------------------------------
# Child-handle synchronization: poll, signal and reap under one lock
# ---------------------------------------------------------------------------


class _RecordingLock:
    """A re-entrant lock that can say whether the calling thread holds it."""

    def __init__(self):
        self._lock = threading.RLock()
        self._owner = None
        self._depth = 0

    def __enter__(self):
        self._lock.acquire()
        self._owner = threading.get_ident()
        self._depth += 1
        return self

    def __exit__(self, *exc):
        self._depth -= 1
        if self._depth == 0:
            self._owner = None
        self._lock.release()

    def held(self):
        return self._owner == threading.get_ident() and self._depth > 0


class _LockCheckedChild(_Child):
    """A child that fails the test if polled or signalled outside the lock."""

    lock = None
    unlocked: list = []

    def _check(self, operation):
        if not _LockCheckedChild.lock.held():
            _LockCheckedChild.unlocked.append(operation)

    def poll(self):
        self._check("poll")
        return super().poll()

    def terminate(self):
        self._check("terminate")
        super().terminate()

    def kill(self):
        self._check("kill")
        super().kill()


def test_every_poll_and_signal_of_the_child_holds_the_process_lock(
    tmp_path, harness, monkeypatch,
):
    sup = _supervisor(tmp_path)
    lock = _RecordingLock()
    sup._process_lock = lock
    monkeypatch.setattr(_LockCheckedChild, "lock", lock)
    monkeypatch.setattr(_LockCheckedChild, "unlocked", [])
    monkeypatch.setattr(ps.subprocess, "Popen", _LockCheckedChild)

    assert sup.start(wait_for_health=False) is True
    _serve_both(harness, 4321)
    assert sup.running is True
    assert sup.owns_collector() is True
    sup.stop(timeout=1.0)

    assert _LockCheckedChild.unlocked == []
    assert _Child.instances[-1].signals == ["terminate"]


def test_a_concurrent_check_cannot_reap_between_poll_and_signal(tmp_path, harness):
    """CPython's ``send_signal`` polls, then signals, without holding its own
    lock across both (bpo-38630). With the supervisor's lock held across
    them, an ownership check on another thread waits until the signal has
    been sent instead of reaping in between."""
    events: list = []
    inside_signal = threading.Event()

    class _SlowToSignal(_Child):
        def terminate(self):
            events.append("signal-begin")
            inside_signal.set()
            time.sleep(0.05)  # a concurrent poll would land here without the lock
            events.append("signal-end")
            super().terminate()

        def poll(self):
            if threading.current_thread() is not threading.main_thread():
                events.append("other-thread-poll")
            return super().poll()

    sup = _supervisor(tmp_path)
    sup.process = _SlowToSignal(["stub"])

    def concurrent_check():
        inside_signal.wait(timeout=5)
        sup.owns_collector()

    checker = threading.Thread(target=concurrent_check)
    checker.start()
    sup._signal_child(sup.process, force=False)
    checker.join(timeout=5)

    assert not checker.is_alive()
    assert events.index("other-thread-poll") > events.index("signal-end")


def test_ownership_check_reads_the_live_handles_pid_not_a_stale_identity(
    tmp_path, harness,
):
    """After a restart, the previous child's recorded PID may belong to another
    process that now holds the port. The check reads the live handle's PID."""
    harness.table.add(1111, started_at=11.0)
    harness.serve(1111, [6006])  # reused PID of a previous child, now foreign
    sup = _supervisor(tmp_path)
    sup._spawned_identity = ps.ProcessIdentity(1111, 11.0, "linux:old")
    sup.process = _Child(["stub"])  # the new child, not yet listening

    assert sup.owns_collector() is False


class _DetachedAfterFirstRead(ps.PhoenixSupervisor):
    """``process`` reads as the child once, then as ``None``: what a concurrent
    detach between two reads of the attribute looks like to the reader."""

    reads = 0

    @property
    def process(self):
        self.reads += 1
        return self._handle if self.reads == 1 else None

    @process.setter
    def process(self, value):
        self._handle = value


def test_handle_is_read_once_per_check(tmp_path, harness):
    sup = _DetachedAfterFirstRead(working_dir=tmp_path / "host-b")
    sup.process = _Child(["stub"])
    sup.reads = 0

    # A double read (``self.process is not None and self.process.poll()``)
    # would raise AttributeError on the second, detached read.
    assert sup.running is True
    assert sup.running is False


@pytest.mark.skipif(not hasattr(signal, "SIGCHLD"), reason="POSIX SIGCHLD only")
def test_ignored_sigchld_refuses_to_spawn(tmp_path, harness, monkeypatch):
    """With SIGCHLD ignored the kernel reaps the child at exit, so its handle no
    longer pins its PID: refuse rather than supervise on a broken invariant."""
    real_getsignal = signal.getsignal
    monkeypatch.setattr(
        ps.signal,
        "getsignal",
        lambda sig: signal.SIG_IGN if sig == signal.SIGCHLD else real_getsignal(sig),
    )
    sup = _supervisor(tmp_path)

    assert sup.start(wait_for_health=False) is False
    assert _Child.instances == []
    assert not sup.pid_file.exists()


def test_stop_escalates_to_kill_through_the_handle(tmp_path, harness, monkeypatch):
    class _Stubborn(_Child):
        def terminate(self):
            self.signals.append("terminate")  # ignored: still running

    monkeypatch.setattr(ps.subprocess, "Popen", _Stubborn)
    monkeypatch.setattr(ps, "_KILL_WAIT_SECONDS", 0.2)
    sup = _supervisor(tmp_path)
    assert sup.start(wait_for_health=False) is True

    sup.stop(timeout=0.2)
    assert _Child.instances[-1].signals == ["terminate", "kill"]
    assert not sup.pid_file.exists()
    _nothing_touched(harness)


class _Unkillable(_Child):
    """A child that ignores every signal, as one stuck in the kernel does."""

    def terminate(self):
        self.signals.append("terminate")

    def kill(self):
        self.signals.append("kill")


def test_a_child_that_outlives_sigkill_keeps_its_record(
    tmp_path, harness, monkeypatch, caplog,
):
    """Its record stays, so the next boot refuses to start beside it."""
    monkeypatch.setattr(ps.subprocess, "Popen", _Unkillable)
    monkeypatch.setattr(ps, "_KILL_WAIT_SECONDS", 0.05)
    sup = _supervisor(tmp_path)
    assert sup.start(wait_for_health=False) is True
    child = _Child.instances[-1]
    written = sup.pid_file.read_bytes()

    with caplog.at_level(logging.ERROR, logger=ps.__name__):
        sup.stop(timeout=0.05)

    assert child.signals == ["terminate", "kill"]
    assert sup.pid_file.read_bytes() == written
    assert sup.process is None  # detached either way
    assert f"PID {child.pid}) did not exit after SIGKILL" in caplog.text
    assert _supervisor(tmp_path).start(wait_for_health=False) is False
    assert len(_Child.instances) == 1
    _nothing_touched(harness)


def test_a_discarded_child_that_ignores_sigterm_is_killed_through_its_handle(
    tmp_path, harness, monkeypatch,
):
    """When start() gives up on a child it just spawned, it escalates."""

    class _Stubborn(_Child):
        def terminate(self):
            self.signals.append("terminate")  # ignored: still running

    def unsecured(self, identity):
        raise ps.PhoenixStorageError("record directory replaced")

    monkeypatch.setattr(ps.subprocess, "Popen", _Stubborn)
    monkeypatch.setattr(ps, "_KILL_WAIT_SECONDS", 0.05)
    monkeypatch.setattr(ps.PhoenixSupervisor, "_write_pid_record", unsecured)
    sup = _supervisor(tmp_path)

    assert sup.start(wait_for_health=False) is False
    assert "PID file could not be secured" in sup.last_refusal
    assert _Child.instances[-1].signals == ["terminate", "kill"]
    assert sup.process is None
    _nothing_touched(harness)


def test_ports_held_by_another_reads_the_listener_table_only(
    tmp_path, harness, monkeypatch,
):
    sup = _supervisor(tmp_path)
    sup.process = _Child(["stub"])
    monkeypatch.setattr(
        ps.PhoenixSupervisor,
        "_port_in_use",
        lambda self, port: (_ for _ in ()).throw(AssertionError("no bind probe")),
    )
    assert sup.ports_held_by_another() == {}  # nothing on either port

    harness.table.add(7000)
    harness.serve(7000, [4317], host=_GRPC_WILDCARD)
    assert sup.ports_held_by_another() == {4317: (7000,)}  # a split bind

    harness.serve(7000, [6006])
    assert sup.ports_held_by_another() == {6006: (7000,), 4317: (7000,)}


def test_a_child_binding_inside_the_cache_window_is_not_another_holder(
    tmp_path, harness,
):
    """The budget-expiry check never reuses a cached "not yet" verdict.

    Another process on the wildcard address makes the verdict decide: with
    the stale "not yet", it would be the only holder left.
    """
    sup = _supervisor(tmp_path)
    assert sup.start(wait_for_health=False) is True
    child = _Child.instances[-1]
    assert sup.owns_collector() is False  # cached: the child has not bound yet

    _serve_both(harness, child.pid)  # it binds before the cache expires
    harness.table.add(7000)
    harness.serve(7000, [6006], host="0.0.0.0")
    assert sup.ports_held_by_another() == {}


def test_a_childs_descendant_on_the_ports_is_not_another_holder(tmp_path, harness):
    """A worker of the child on other addresses is the child, not a collision."""
    sup = _supervisor(tmp_path)
    assert sup.start(wait_for_health=False) is True
    child = _Child.instances[-1]
    harness.table.add(4400, parent=child.pid)
    harness.serve(4400, [6006], host="0.0.0.0")
    harness.serve(4400, [4317], host=_GRPC_WILDCARD)

    assert sup.owns_collector() is False  # HTTP not on the loopback address
    assert sup.ports_held_by_another() == {}

    harness.table.add(7000)
    harness.serve(7000, [6006])
    assert sup.ports_held_by_another() == {6006: (7000,)}


def test_unlistable_descendants_count_every_holder_as_another(
    tmp_path, harness, monkeypatch,
):
    sup = _supervisor(tmp_path)
    assert sup.start(wait_for_health=False) is True
    child = _Child.instances[-1]
    harness.serve(child.pid, [6006], host="0.0.0.0")

    def unreadable(self, pid):
        raise ps.ProcessInspectionError(f"cannot list children of PID {pid}")

    monkeypatch.setattr(type(harness.table), "_descendants", unreadable)
    assert sup.ports_held_by_another() == {6006: (child.pid,)}


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [{6006: (7000,)}, {}])
async def test_budget_expiry_names_a_collision_or_a_slow_start(monkeypatch, held):
    """The budget alone proves neither; the reason says which it saw."""
    from kestrel_sovereign import server

    monkeypatch.setattr(server, "_PHOENIX_STARTUP_BUDGET_SECONDS", 0.0)

    class _Sup:
        def start(self, *, wait_for_health=True):
            return True

        @property
        def running(self):
            return True

        async def is_reachable(self, timeout=2.0):
            return False

        def ports_held_by_another(self):
            return held

    app = types.SimpleNamespace(
        state=types.SimpleNamespace(
            phoenix=object(), phoenix_disabled_reason=None, phoenix_start_task=None
        )
    )

    await server._supervise_phoenix_startup(app, _Sup())

    reason = app.state.phoenix_disabled_reason
    if held:
        assert "another process holds this host's Phoenix ports (port 6006 by PID 7000)" in reason
    else:
        assert "did not become reachable" in reason


# ---------------------------------------------------------------------------
# The lifespan's Phoenix setup, tested without the rest of the lifespan
# ---------------------------------------------------------------------------


@pytest.fixture
def setup_env(monkeypatch, tmp_path):
    """A clean Phoenix environment for ``_start_phoenix_supervision``.

    ``unset_environment`` (not ``delenv(raising=False)``) so that values the
    code under test writes into ``os.environ`` are undone at teardown.
    """
    unset_environment(
        monkeypatch,
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "KESTREL_OTEL_PROJECT",
        "KESTREL_PHOENIX_PORT",
        "KESTREL_PHOENIX_GRPC_PORT",
        "KESTREL_PHOENIX_ENABLED",
        ps.PHOENIX_WORKING_DIR_ENV,
    )
    monkeypatch.setenv("KESTREL_HOME", str(tmp_path / "kestrel-home"))
    return types.SimpleNamespace(state=types.SimpleNamespace())


@pytest.mark.asyncio
async def test_phoenix_setup_under_pytest_supervises_nothing(setup_env, harness):
    from kestrel_sovereign import server

    await server._start_phoenix_supervision(setup_env)

    assert setup_env.state.phoenix is None
    assert setup_env.state.phoenix_task is None
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" not in os.environ
    assert _Child.instances == []


@pytest.mark.asyncio
async def test_phoenix_setup_when_custody_fails_supervises_nothing(
    setup_env, harness, monkeypatch,
):
    from kestrel_sovereign import server

    monkeypatch.setattr(ps, "should_supervise_phoenix", lambda: True)

    def deny(_self):
        raise ps.PhoenixStorageError("test custody denial")

    monkeypatch.setattr(ps.PhoenixSupervisor, "prepare_storage", deny)

    await server._start_phoenix_supervision(setup_env)

    assert setup_env.state.phoenix is None
    assert setup_env.state.phoenix_disabled_reason.startswith(
        "private trace-store custody could not be established: test custody denial"
    )
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" not in os.environ
    assert "KESTREL_OTEL_PROJECT" not in os.environ


@pytest.mark.asyncio
async def test_phoenix_setup_refuses_a_foreign_collector(
    setup_env, harness, monkeypatch,
):
    from kestrel_sovereign import server

    monkeypatch.setattr(ps, "should_supervise_phoenix", lambda: True)
    harness.table.add(7000)
    harness.serve(7000, [ps.DEFAULT_PHOENIX_PORT])
    harness.healthy_ports.add(ps.DEFAULT_PHOENIX_PORT)

    await server._start_phoenix_supervision(setup_env)

    assert setup_env.state.phoenix is None
    reason = setup_env.state.phoenix_disabled_reason
    assert reason.startswith("its ports or PID record are not clear: ")  # as start() says
    assert "did not spawn" in reason and "custody" not in reason
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" not in os.environ
    assert "KESTREL_OTEL_PROJECT" not in os.environ
    assert _Child.instances == []
    _nothing_touched(harness)


@pytest.mark.asyncio
async def test_phoenix_setup_supervises_without_an_endpoint_when_ports_are_clear(
    setup_env, harness, monkeypatch,
):
    """Clear ports: background supervision starts with this supervisor and the
    project is defaulted, but no OTLP endpoint is set (rv-4668-1)."""
    from kestrel_sovereign import server

    monkeypatch.setattr(ps, "should_supervise_phoenix", lambda: True)
    supervised: list = []

    async def record(app, supervisor):
        supervised.append(supervisor)

    monkeypatch.setattr(server, "_supervise_phoenix_startup", record)

    await server._start_phoenix_supervision(setup_env)
    await setup_env.state.phoenix_task

    assert isinstance(setup_env.state.phoenix, ps.PhoenixSupervisor)
    assert supervised == [setup_env.state.phoenix]
    assert setup_env.state.phoenix_disabled_reason is None
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" not in os.environ
    assert os.environ["KESTREL_OTEL_PROJECT"] == ps.DEFAULT_OTEL_PROJECT
    assert _Child.instances == []  # spawning is the background task's job
    _nothing_touched(harness)


@pytest.mark.asyncio
async def test_phoenix_setup_error_is_reported_and_supervises_nothing(
    setup_env, harness, monkeypatch,
):
    """A setup error leaves tracing off with the reason recorded."""
    from kestrel_sovereign import server

    monkeypatch.setattr(ps, "should_supervise_phoenix", lambda: True)

    def broken(env):
        raise RuntimeError("project wiring broke")

    monkeypatch.setattr(ps, "autowire_otel_project", broken)

    await server._start_phoenix_supervision(setup_env)

    assert setup_env.state.phoenix is None
    assert setup_env.state.phoenix_task is None
    assert "supervision setup failed" in setup_env.state.phoenix_disabled_reason
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" not in os.environ
    assert _Child.instances == []
    _nothing_touched(harness)


# ---------------------------------------------------------------------------
# Review follow-ups (P3): fail closed on errors, identity under the lock
# ---------------------------------------------------------------------------


def test_port_in_use_fails_closed_when_the_probe_socket_cannot_be_created(monkeypatch):
    def exhausted(family, kind):
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(ps.socket, "socket", exhausted)
    assert ps.port_in_use(LOOPBACK, 6006) is True


def test_new_childs_identity_is_read_under_the_process_lock(tmp_path, harness, monkeypatch):
    sup = _supervisor(tmp_path)
    lock = _RecordingLock()
    sup._process_lock = lock
    unlocked: list = []
    real_start_time = harness.table.start_time
    real_birth_identity = harness.table.birth_identity

    def start_time(pid):
        if not lock.held():
            unlocked.append("start_time")
        return real_start_time(pid)

    def birth_identity(pid):
        if not lock.held():
            unlocked.append("birth_identity")
        return real_birth_identity(pid)

    monkeypatch.setattr(harness.table, "start_time", start_time)
    monkeypatch.setattr(harness.table, "birth_identity", birth_identity)

    assert sup.start(wait_for_health=False) is True
    assert unlocked == []
    assert json.loads(sup.pid_file.read_text())["pid"] == 4321
