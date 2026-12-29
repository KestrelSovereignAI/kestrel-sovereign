"""Changes approved in one agent’s chat apply to just the named local peer."""

import asyncio
import json
import os
import secrets
import socket
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from urllib import request
from urllib.error import HTTPError, URLError

import pytest

from kestrel_sovereign.cli_demo import _build_smoke_env, _ephemeral_data_key
from scripts.setup_demo_agent import build_demo_kestrel_toml
from tests.shared.caller_turn import caller_turn
from tests.shared.genesis_audit import deterministic_safe_genesis_auditor


def _install_isolated_mail_tools(home, env):
    """A real stdio SDK process with an offline inventory. No mail provider."""
    service = home / "mail-inventory"
    service.write_text(
        f"#!{sys.executable}\n"
        "import asyncio\n"
        "from kestrel_sdk.isolated_feature import IsolatedFeatureService, ToolMetadata\n"
        "service = IsolatedFeatureService(name='email', version='1.0.0')\n"
        "def inventory(args):\n"
        "    raise AssertionError('Changing a permission must not run the tool')\n"
        "for name in ('email_read', 'email_send', 'email_status', 'email_inbox'):\n"
        "    service.register_tool(ToolMetadata(name=name, description='Mail inventory',\n"
        "        input_schema={'type':'object', 'properties':{}}), inventory)\n"
        "asyncio.run(service.run_stdio())\n"
    )
    service.chmod(0o700)
    dist = home / "mail_inventory-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: mail-inventory\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text(
        "[kestrel_sovereign.features]\nEmailFeature = mail_inventory:EmailFeature\n"
    )
    (dist / "pyproject.toml").write_text(
        '[tool.kestrel.feature]\nruntime = "isolated-venv"\nservice = "mail-inventory"\n'
    )
    env["KESTREL_FEATURE_EMAILFEATURE_BIN"] = str(service)


def _levels(fetch, agent):
    tree = fetch(f"/api/agents/{agent}/api/security/permissions/tree")["tree"]
    return {(f["name"], t["name"]): t["level"] for f in tree for t in f["tools"]}


def test_approve_peer_feature_changes_from_chat(tmp_path, monkeypatch):
    pytest.importorskip("kestrel_feature_kestrel_admin.feature", exc_type=ImportError)
    home = tmp_path
    folder = str(home)
    env = _build_smoke_env(
        {"PATH": os.environ["PATH"]}, home, home, _ephemeral_data_key()
    )
    env.pop("KESTREL_DEMO_SERVER")
    env.update(
        KESTREL_MULTI_AGENT_CONFIG=str(home / "multi_agent.toml"),
        KESTREL_API_KEY=secrets.token_urlsafe(32),
        AWS_EC2_METADATA_DISABLED="true",
        PYTHONPATH=folder,
    )
    _install_isolated_mail_tools(home, env)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    from kestrel_sovereign.inception_service import create_kestrel_identity_async

    route = (
        build_demo_kestrel_toml(local_llm_only=True)
        .replace("http://localhost:11434", "http://127.0.0.1:1")
        .replace('model           = "auto"', 'model           = "llama3.2"')
    )
    (home / "kestrel.toml").write_text(route)
    (home / "peer_fixture.py").write_text("""
from kestrel_sovereign.features.base import Feature
class PeerFixtureFeature(Feature):
    tool_description = "A fixture with public and private settings."
    config_schema = {"type": "object", "properties": {
        "limit": {"type": "integer", "minimum": 1},
        "mode": {"type": "string"},
        "opaque_options": {"type": "object"},
        "credential": {"type": "string", "writeOnly": True},
    }}
    async def initialize(self):
        self.values = await self.load_persisted_config() or {
            "limit": 2, "mode": "test-setting", "credential": "synthetic-value",
            "opaque_options": {"prior": True},
        }
    async def get_config(self):
        return dict(self.values)
    async def set_config(self, config):
        self.values = dict(config)
        await self.persist_config(self.values)

class RoutedPeerFixtureFeature(Feature):
    tool_description = "A fixture that discovers its router during initialization."
    async def initialize(self):
        self.ready = True
    def get_router(self):
        if not getattr(self, "ready", False):
            return None
        from fastapi import APIRouter
        return APIRouter()
""")
    dist = home / "peer_fixture-0.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: peer-fixture\nVersion: 0.1\n")
    (dist / "entry_points.txt").write_text(
        "[kestrel_sovereign.features]\n"
        "PeerFixtureFeature = peer_fixture:PeerFixtureFeature\n"
        "RoutedPeerFixtureFeature = peer_fixture:RoutedPeerFixtureFeature\n"
    )

    async def make_agents():
        for name in ("emma", "nellie"):
            data = home / name
            data.mkdir()
            await create_kestrel_identity_async(
                output_dir=str(data),
                agent_name=name,
                is_test_instance=False,
                genesis_auditor=deterministic_safe_genesis_auditor,
                genesis_audit_provenance="test:peer-admin-smoke",
            )
            (data / "kestrel.toml").write_text(route)

    asyncio.run(make_agents())
    with socket.socket() as port_socket:
        port_socket.bind(("127.0.0.1", 0))
        port = port_socket.getsockname()[1]
    (home / "multi_agent.toml").write_text(f'''[host]
port = {port}
bind = "127.0.0.1"
[agents.emma]
data_dir = "{home / "emma"}"
port = 19001
features = ["KestrelAdminFeature", "BootstrapFeature"]
[agents.nellie]
data_dir = "{home / "nellie"}"
port = 19002
features = ["BootstrapFeature", "EmailFeature"]
''')

    def fetch(path, payload=None, *, method=None):
        req = request.Request(
            f"http://127.0.0.1:{port}{path}",
            method=method,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={
                "X-API-Key": env["KESTREL_API_KEY"],
                "Content-Type": "application/json",
            },
        )
        with request.urlopen(req, timeout=18) as response:
            return json.load(response)

    def invoke(message):
        return fetch("/api/agents/emma/api/agent/invoke", {"input": message})[
            "response"
        ]

    def wait_until(getter):
        for _ in range(120):
            try:
                if value := getter():
                    return value
            except (ConnectionError, URLError):
                if server.poll() is not None:
                    raise
            time.sleep(0.1)
        raise RuntimeError("Timed out waiting for host or approval")

    def names(agent):
        return {
            row["name"]
            for row in fetch(f"/api/agents/{agent}/api/features/installed")["features"]
        }

    approval_path = "/api/agents/emma/api/security"

    def decide(pending, approved, scope="once"):
        return fetch(
            approval_path + "/approve",
            {"approval_id": pending["id"], "approved": approved, "scope": scope},
        )

    def wait_pending():
        pending = fetch(approval_path + "/pending")["pending"]
        return pending[0] if pending else None

    @contextmanager
    def running_host():
        with (home / "server.log").open("w") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "kestrel_sovereign.server",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ],
                cwd=home,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        try:
            yield process
        except BaseException:
            print((home / "server.log").read_text()[-8000:])
            raise
        finally:
            process.terminate()
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    with running_host() as server:
        wait_until(lambda: fetch("/api/agents"))
        assert "default personality" in invoke("!skip-discovery").lower()
        assert "KestrelAdminFeature" in names("emma")
        assert "KestrelAdminFeature" not in names("nellie")
        config_url = "/api/agents/nellie/api/features/PeerFixtureFeature/config"
        with ThreadPoolExecutor() as pool:
            command = "!admin-load-feature nellie PeerFixtureFeature"
            future = pool.submit(invoke, command)
            pending = wait_until(wait_pending)
            assert pending["once_only"] and pending["args"]["agent"] == "nellie"
            assert pending["args"]["agent_did"].startswith("did:web:")
            assert "PeerFixtureFeature" not in names("nellie")
            with pytest.raises(HTTPError) as error:
                decide(pending, True, "always")
            assert error.value.code == 400
            decide(pending, False)
            assert "declined" in future.result(timeout=10).lower()
            assert "PeerFixtureFeature" not in names("nellie")
            future = pool.submit(invoke, command)
            decide(wait_until(wait_pending), True)
            load_result = future.result(timeout=10)
            assert "Loaded PeerFixtureFeature on nellie" in load_result, load_result
            assert "PeerFixtureFeature" in names(
                "nellie"
            ) and "PeerFixtureFeature" not in names("emma")
            cfg = fetch(config_url)
            assert cfg["config"]["limit"] == 2 and cfg["secrets_set"]["credential"]
            command = (
                """!admin-configure-feature nellie PeerFixtureFeature '{"limit":8}'"""
            )
            future = pool.submit(invoke, command)
            pending = wait_until(wait_pending)
            assert pending["once_only"] and pending["args"]["settings"] == {"limit": 8}
            assert fetch(config_url)["config"]["limit"] == 2
            decide(pending, True)
            config_result = future.result(timeout=10)
            assert "Configured PeerFixtureFeature on nellie" in config_result, (
                config_result
            )
            cfg = fetch(config_url)
            assert (
                cfg["config"]
                == {
                    "limit": 8,
                    "mode": "test-setting",
                    "opaque_options": {"prior": True},
                }
                and cfg["secrets_set"]["credential"]
            )
            assert "synthetic-value" not in config_result
            refused = invoke(
                """!admin-configure-feature nellie PeerFixtureFeature '{"credential":"test"}'"""
            )
            assert "non-secret" in refused and wait_pending() is None, refused
            refused = invoke(
                """!admin-configure-feature nellie PeerFixtureFeature '{"opaque_options":{}}'"""
            )
            assert "non-secret" in refused and wait_pending() is None, refused
            assert fetch(config_url)["config"]["opaque_options"] == {"prior": True}

            # An isolated dispatch and two leaves share one sovereign decision.
            before = _levels(fetch, "nellie")
            source = _levels(fetch, "emma")
            tools = ("email_feature", "email_read", "email_send")
            assert "EmailFeature" in names("nellie")
            inventory = invoke("!admin-peer-features nellie EmailFeature")
            assert all(
                t in inventory for t in (*tools, "email_inbox", "email_status")
            ), inventory
            assert all(before["EmailFeature", tool] == "ask" for tool in tools)
            peer_security = "/api/agents/nellie/api/security"
            assert fetch(peer_security + "/auto-mode")["scope"] == "off"
            command = (
                "!admin-set-permissions nellie EmailFeature '"
                + json.dumps(dict.fromkeys(tools, "auto"))
                + "'"
            )
            refused = invoke(command.replace("email_read", "not_a_mail_tool"))
            assert "active tools" in refused and wait_pending() is None, refused
            # Global Auto on the admin cannot make this decision for the operator.
            fetch(approval_path + "/auto-mode", {"scope": "session"})
            future = pool.submit(invoke, command)
            pending = wait_until(wait_pending)
            assert (
                pending["once_only"]
                and pending["tool"] == "kestrel_admin_set_permissions"
            )
            args = pending["args"]
            assert args["feature"] == "EmailFeature" and args["global_auto"] == "off"
            assert args["agent"] == "nellie" and args["agent_did"].startswith(
                "did:web:"
            )
            assert args["admin_did"] != args["agent_did"] and args["actor"]
            assert args["changes"] == [
                {
                    "tool": t,
                    "current": "ask",
                    "effective": "ask",
                    "proposed": "auto",
                    "effective_after": "auto",
                }
                for t in tools
            ]
            assert json.loads(pending["command_preview"]) == args
            assert _levels(fetch, "nellie") == before
            with pytest.raises(HTTPError) as invalid:
                decide(pending, True, "session")
            assert invalid.value.code == 400
            decide(pending, False)
            assert "declined" in future.result(timeout=10).lower()
            assert _levels(fetch, "nellie") == before

            future = pool.submit(invoke, command)
            pending = wait_until(wait_pending)
            target = {"feature": "EmailFeature", "tool": "email_send"}
            fetch(peer_security + "/permissions", {**target, "level": "always_ask"})
            decide(pending, True)
            stale = future.result(timeout=10)
            assert "changed" in stale, stale
            assert _levels(fetch, "nellie") == {
                **before,
                ("EmailFeature", "email_send"): "always_ask",
            }
            fetch(peer_security + "/permissions", {**target, "level": "ask"})

            future = pool.submit(invoke, command)
            decide(wait_until(wait_pending), True)
            result = future.result(timeout=10)
            assert "Applied 3" in result and "Global Auto remains off" in result, result
            assert all(f"{tool} → auto" in result for tool in tools), result
            assert wait_pending() is None and _levels(fetch, "emma") == source
            after = {**before, **{("EmailFeature", t): "auto" for t in tools}}
            assert _levels(fetch, "nellie") == after
            assert fetch(peer_security + "/auto-mode")["scope"] == "off"
            audit = fetch(peer_security + "/audit")["logs"]
            (record,) = [r for r in audit if r["action"] == "peer_permission_change"]
            assert record["decision"] == "applied"
            receipt = json.loads(record["args_summary"])
            approval_id = receipt.pop("approval_audit_id")
            assert receipt == args
            approvals = [
                r
                for r in fetch(approval_path + "/audit")["logs"]
                if r["action"] == "peer_permission_change"
            ]
            assert [r["decision"] for r in approvals] == [
                "user_approved",
                "not_applied",
                "user_approved",
                "user_denied",
            ]
            assert approvals[0]["id"] == approval_id
            refusal = json.loads(approvals[1]["args_summary"])
            assert refusal.pop("approval_audit_id") == approvals[2]["id"]
            assert refusal.pop("reason") == "revalidation_failed"
            assert refusal == args
            assert json.loads(approvals[-1]["args_summary"]) == args

            future = pool.submit(
                invoke,
                "!admin-load-feature nellie RoutedPeerFixtureFeature",
            )
            decide(wait_until(wait_pending), True)
            routed = future.result(timeout=10)
            assert "will load on nellie at its next restart" in routed, routed
            assert "RoutedPeerFixtureFeature" not in names("nellie")

            # Retire the local fixture while a second change is pending. The
            # same data directory will be reopened by the next host below.
            future = pool.submit(invoke, command.replace('"auto"', '"deny"'))
            pending = wait_until(wait_pending)
            fetch("/api/agents/nellie?offboard_runtime=false", method="DELETE")
            decide(pending, True)
            withdrawn = future.result(timeout=10)
            assert "running local agent" in withdrawn, withdrawn
            retired = [
                r
                for r in fetch(approval_path + "/audit")["logs"]
                if r["action"] == "peer_permission_change"
            ]
            assert retired[0]["decision"] == "not_applied"
            assert (
                json.loads(retired[0]["args_summary"])["approval_audit_id"]
                == retired[1]["id"]
            )

    # The first disposable host has exited. Exercise an unavailable decision
    # audit on the next boot without modifying either running agent's files.
    with closing(sqlite3.connect(home / "emma" / "kestrel_prime.db")) as db:
        db.execute("""
            CREATE TRIGGER refuse_admin_receipt BEFORE INSERT ON security_audit_log
            WHEN NEW.action = 'peer_permission_change'
            BEGIN SELECT RAISE(ABORT, 'decision unavailable'); END
        """)
        db.commit()

    with running_host() as server:
        wait_until(lambda: fetch("/api/agents"))
        assert "RoutedPeerFixtureFeature" in names("nellie")
        persisted = _levels(fetch, "nellie")
        assert all(
            persisted[key] == after[key] for key in after if key[0] == "EmailFeature"
        )
        assert "PeerFixtureFeature" in names("nellie")
        assert "PeerFixtureFeature" not in names("emma")
        cfg = fetch(config_url)
        assert cfg["config"] == {
            "limit": 8,
            "mode": "test-setting",
            "opaque_options": {"prior": True},
        }
        assert cfg["secrets_set"]["credential"]

        with ThreadPoolExecutor() as pool:
            future = pool.submit(invoke, command.replace('"auto"', '"deny"'))
            pending = wait_until(wait_pending)
            assert decide(pending, True)["persisted"] is False
            assert "recorded one-time approval" in future.result(timeout=10)
            assert _levels(fetch, "nellie") == persisted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["stop", "stale", "busy", "unreadable", "write_failed"]
)
async def test_peer_permission_outcome_at_admission(tmp_path, monkeypatch, case):
    """Show an accurate result and retain the audit even if Stop races a refusal."""
    from types import SimpleNamespace

    admin_module = pytest.importorskip(
        "kestrel_feature_kestrel_admin.feature", exc_type=ImportError
    )
    from kestrel_sovereign.auth import CallerContext
    from kestrel_sovereign.features.model.feature import ModelAgent
    from kestrel_sovereign.features.peer_administration import (
        request_peer_feature_change,
    )
    from kestrel_sovereign.features.security.approval_queue import ApprovalQueue
    from kestrel_sovereign.features.security.feature import SecurityFeature
    from kestrel_sovereign.features.security.permissions import (
        PermissionLevel,
        PermissionStore,
    )
    from kestrel_sovereign.multi_agent.agent_manager import AgentManager

    waiting = asyncio.Event()
    writing = asyncio.Event()

    class ObservedStore(PermissionStore):
        async def log_decision(self, *args, **kwargs):
            if waiting.is_set():
                writing.set()
            return await super().log_decision(*args, **kwargs)

    class AdmissionLock(asyncio.Lock):
        async def acquire(self):
            if self.locked():
                waiting.set()
            return await super().acquire()

    manager = AgentManager(base_data_dir=tmp_path, startup_runtime_env={})
    for name in ("emma", "nellie"):
        agent = SimpleNamespace(
            did=f"did:test:{name}",
            _agent_manager=manager,
            _persisted_spawn_mandate=None,
            features={},
        )
        manager._agents[name] = agent
        manager._agent_names[agent.did] = name
        security = SecurityFeature(agent)
        agent.features[security.name] = security
        security.permission_store = ObservedStore(str(tmp_path / f"{name}.db"))
        await security.permission_store.initialize()

    source, target = manager.get_agent("emma"), manager.get_agent("nellie")
    source._allowed_features = {"KestrelAdminFeature"}
    admin = admin_module.KestrelAdminFeature(source)
    source.features[admin.name] = admin
    feature = ModelAgent(target)
    target.features[feature.name] = feature
    store = target.features["SecurityFeature"].permission_store
    await store.register_tool(feature.name, feature.tool_name, PermissionLevel.ASK)
    key = secrets.token_urlsafe(32)
    monkeypatch.setenv("KESTREL_API_KEY", key)
    operator = CallerContext.sovereign(credential=key)
    security = source.features["SecurityFeature"]
    pending = asyncio.Queue()
    security.approval_queue = ApprovalQueue(
        permission_store=security.permission_store, on_request_added=pending.put
    )

    async def propose():
        # The operator writes this turn; a Sovereign request needs that.
        with caller_turn(operator):
            return await request_peer_feature_change(
                admin,
                "kestrel_admin_set_permissions",
                "nellie",
                feature.name,
                permissions={feature.tool_name: "auto"},
            )

    if case == "unreadable":
        with closing(sqlite3.connect(store.db_path)) as db:
            db.execute("ALTER TABLE security_permissions RENAME TO offline")
            try:
                result = await asyncio.wait_for(propose(), timeout=5)
                assert (
                    "could not read" in result.error.lower()
                    and "no approval" in result.error.lower()
                )
                assert (
                    pending.empty()
                    and not await security.permission_store.get_audit_log()
                )
            finally:
                db.execute("ALTER TABLE offline RENAME TO security_permissions")
        assert (
            await store.get_permission(feature.name, feature.tool_name)
            == PermissionLevel.ASK
        )
        return

    target._feature_config_update_lock = AdmissionLock()
    async with asyncio.timeout(15), asyncio.TaskGroup() as tasks:
        async with target._feature_config_update_lock:
            change = tasks.create_task(propose())
            queued = tasks.create_task(pending.get())
            await asyncio.wait((queued, change), return_when=asyncio.FIRST_COMPLETED)
            assert not change.done(), change.result()
            request = await queued
            decision = await security.approval_queue.submit_decision(
                request.id, True, "once", operator_caller=operator
            )
            assert decision.persisted
            await waiting.wait()
            if case == "busy":
                result = await change
                assert (
                    "busy" in result.error.lower()
                    and "no permissions changed" in result.error.lower()
                )
                reason = "admission_timeout"
            elif case == "stale":
                del target.features[feature.name]
                reason = "revalidation_failed"
            elif case == "write_failed":
                with closing(sqlite3.connect(store.db_path)) as db:
                    db.execute(
                        "CREATE TRIGGER fail_write BEFORE UPDATE ON security_permissions "
                        "BEGIN SELECT RAISE(ABORT, 'write refused'); END"
                    )
                reason = "application_error"
            else:
                change.cancel()
                reason = "interrupted"

        if case != "busy":
            # The first Stop or failed application starts the outcome write.
            # Interrupt it while its real database is held by a second writer.
            with closing(sqlite3.connect(security.permission_store.db_path)) as blocker:
                blocker.execute("BEGIN IMMEDIATE")
                await writing.wait()
                change.cancel()
                await asyncio.sleep(0)
                assert not change.done()
            with pytest.raises(asyncio.CancelledError):
                await change

    assert (
        await store.get_permission(feature.name, feature.tool_name)
        == PermissionLevel.ASK
    )
    assert not await store.get_audit_log()
    outcome, approval = await security.permission_store.get_audit_log()
    assert approval["decision"] == "user_approved"
    assert outcome["decision"] == (
        "unconfirmed" if case in {"stop", "write_failed"} else "not_applied"
    )
    assert json.loads(outcome["args_summary"]) == {
        **request.tool_args,
        "approval_audit_id": approval["id"],
        "reason": reason,
    }
