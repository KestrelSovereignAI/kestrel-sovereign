"""Changes approved in one agent’s chat apply to just the named local peer."""

import asyncio
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from urllib import request
from urllib.error import HTTPError, URLError

import pytest

from kestrel_sovereign.cli_demo import _build_smoke_env, _ephemeral_data_key
from scripts.setup_demo_agent import build_demo_kestrel_toml
from tests.shared.genesis_audit import deterministic_safe_genesis_auditor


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
features = ["BootstrapFeature"]
''')

    def fetch(path, payload=None):
        req = request.Request(
            f"http://127.0.0.1:{port}{path}",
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

            future = pool.submit(
                invoke,
                "!admin-load-feature nellie RoutedPeerFixtureFeature",
            )
            decide(wait_until(wait_pending), True)
            routed = future.result(timeout=10)
            assert "will load on nellie at its next restart" in routed, routed
            assert "RoutedPeerFixtureFeature" not in names("nellie")

    with running_host() as server:
        wait_until(lambda: fetch("/api/agents"))
        assert "RoutedPeerFixtureFeature" in names("nellie")
        assert "PeerFixtureFeature" in names("nellie")
        assert "PeerFixtureFeature" not in names("emma")
        cfg = fetch(config_url)
        assert cfg["config"] == {
            "limit": 8,
            "mode": "test-setting",
            "opaque_options": {"prior": True},
        }
        assert cfg["secrets_set"]["credential"]
