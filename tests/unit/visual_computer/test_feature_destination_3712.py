"""Local-only refuses a remote visual environment through the feature's own check (#3712).

#3712 asks that local-only refuse remote inference, environment and
materialization. The runtime asks its ``check_destination`` before it looks up
any provider, and again before every later use of a session: observation,
action and workspace transfer. The visual computer feature supplies that check
from the agent's privacy ``processing`` setting. The runtime tests inject their
own check, so these drive the feature's.

Two keys decide, and both are required. The host must list ``remote`` in
``permitted_locations``, and the agent's processing must be ``cloud``. Each
refusal names its own reason, which is how these tests tell the keys apart:
the HTTP body carries only ``visual_access_denied`` for either.
"""
from contextlib import asynccontextmanager
import json

import pytest
from kestrel_sdk.computer_use import EnvironmentRequest
from kestrel_sdk.operator import OperatorAuthorizationError

from kestrel_sovereign.auth import CallerContext, caller_context_scope
from kestrel_sovereign.visual_computer.runtime import VisualAction
from tests.unit.visual_computer.conftest import Adapter
from tests.unit.visual_computer.test_host import AUTH, KEY, intent, path, serve_visual_hosts

PROCESSING_REFUSED = "privacy processing policy does not permit a remote visual environment"
NOT_GRANTED = "visual destination is not granted"
BOTH = ["local", "remote"]


class RemoteAdapter(Adapter):
    """The harness adapter as a remote environment, counting what the provider was asked."""

    def __init__(self):
        super().__init__(location="remote")
        self.provider_calls = 0

    async def capabilities(self):
        self.provider_calls += 1
        return await super().capabilities()


def remote_intent():
    return intent() | {"location": "remote"}


@asynccontextmanager
async def bound(feature):
    caller = CallerContext.sovereign(credential=KEY)
    with caller_context_scope(caller):
        async with feature._bind_context(caller) as context:
            yield context


async def admit(feature):
    async with bound(feature) as context:
        # As the admission route does: the JSON body, validated with the caller's scope.
        value = remote_intent() | {"scope": feature.runtime.scope(context).model_dump(mode="json")}
        return await feature.runtime.admit(context, EnvironmentRequest.model_validate_json(json.dumps(value)))


@pytest.mark.asyncio
@pytest.mark.parametrize("processing", ["local", "trusted"])
async def test_a_remote_environment_is_refused_unless_processing_is_cloud(harness, monkeypatch, processing):
    adapter = RemoteAdapter()
    async with serve_visual_hosts(harness, monkeypatch, adapter=adapter, permitted_locations=BOTH) as (client, agents, _):
        agent = agents["kite"]
        agent.privacy_config.processing = processing
        response = await client.post(path()+"/requests", headers=AUTH, json=remote_intent())
        assert response.status_code == 403, response.text
        assert response.json() == {"error": {"code": "visual_access_denied"}}
        with pytest.raises(OperatorAuthorizationError, match=PROCESSING_REFUSED):
            await admit(agent.features["VisualComputerFeature"])
        # Refused before the provider was asked anything, and nothing was kept.
        assert adapter.provider_calls == 0 and adapter.acquires == 0
        assert (await client.get(path()+"/sessions", headers=AUTH)).json() == []


@pytest.mark.asyncio
async def test_cloud_processing_alone_does_not_permit_a_remote_environment(harness, monkeypatch):
    adapter = RemoteAdapter()
    async with serve_visual_hosts(harness, monkeypatch, adapter=adapter) as (client, agents, _):
        agent = agents["kite"]
        assert agent.privacy_config.processing == "cloud"
        response = await client.post(path()+"/requests", headers=AUTH, json=remote_intent())
        assert response.status_code == 403, response.text
        with pytest.raises(OperatorAuthorizationError, match=NOT_GRANTED):
            await admit(agent.features["VisualComputerFeature"])
        assert adapter.provider_calls == 0 and adapter.acquires == 0


@pytest.mark.asyncio
async def test_cloud_processing_and_a_remote_grant_together_admit_it(harness, monkeypatch):
    adapter = RemoteAdapter()
    async with serve_visual_hosts(harness, monkeypatch, adapter=adapter, permitted_locations=BOTH) as (client, agents, _):
        assert agents["kite"].privacy_config.processing == "cloud"
        response = await client.post(path()+"/requests", headers=AUTH, json=remote_intent())
        assert response.status_code == 200, response.text
        sid = response.json()["session_id"]
        assert adapter.provider_calls > 0 and adapter.acquires == 1
        assert (await client.get(path()+f"/sessions/{sid}/observation", headers=AUTH)).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("processing", ["local", "trusted"])
async def test_leaving_cloud_processing_refuses_every_later_use_of_a_remote_session(harness, monkeypatch, processing):
    adapter = RemoteAdapter()
    async with serve_visual_hosts(harness, monkeypatch, adapter=adapter, permitted_locations=BOTH) as (client, agents, _):
        agent = agents["kite"]
        feature = agent.features["VisualComputerFeature"]
        response = await client.post(path()+"/requests", headers=AUTH, json=remote_intent())
        assert response.status_code == 200, response.text
        sid = response.json()["session_id"]
        stop = {"request_id": "pause", "session_id": sid, "expected_control_epoch": 0, "operation": "pause"}
        assert (await client.post(path()+f"/sessions/{sid}/stop", headers=AUTH, json=stop)).json()["stopped"] is True
        async with bound(feature) as context:
            async with feature.runtime.session_operation(context, sid):
                pass  # a workspace transfer may use the paused session while processing is cloud

        agent.privacy_config.processing = processing
        observed = await client.get(path()+f"/sessions/{sid}/observation", headers=AUTH)
        assert observed.status_code == 403, observed.text
        async with bound(feature) as context:
            # Workspace materialization and saving go through this operation.
            with pytest.raises(OperatorAuthorizationError, match=PROCESSING_REFUSED):
                async with feature.runtime.session_operation(context, sid):
                    pytest.fail("a workspace transfer used a remote session under local-only")
            with pytest.raises(OperatorAuthorizationError, match=PROCESSING_REFUSED):
                async with feature.runtime.session_operation(context, sid, VisualAction.OBSERVE):
                    pytest.fail("inference observed a remote session under local-only")
        assert adapter.effects == 0
        # Stopping and releasing stay available, so local-only never strands the lease.
        assert (await client.post(path()+f"/sessions/{sid}/release", headers=AUTH)).json()["released"] is True


@pytest.mark.asyncio
async def test_a_local_environment_needs_no_cloud_processing(harness, monkeypatch):
    async with serve_visual_hosts(harness, monkeypatch, permitted_locations=BOTH) as (client, agents, _):
        agents["kite"].privacy_config.processing = "local"
        response = await client.post(path()+"/requests", headers=AUTH, json=intent())
        assert response.status_code == 200, response.text
        sid = response.json()["session_id"]
        assert (await client.get(path()+f"/sessions/{sid}/observation", headers=AUTH)).status_code == 200
