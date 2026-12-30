"""Withdrawing ``remote`` from the operator's grant refuses every use but teardown (#3712, rv-3712-6).

A grant governs admission and new data going out, not teardown. So once the
operator withdraws ``remote`` from ``permitted_locations``, these are refused
with the grant's own error: a new acquisition, the agent's observe and act,
inference observe, workspace transfer and the human channel. Stop, takeover
and release still go through (rv-3712-5); the RunPod release's own check is
pinned in test_runpod_release_destination_3712.py.

Processing stays ``cloud`` throughout, so every refusal here is the grant's.
"""
from dataclasses import replace

import pytest
from kestrel_sdk.operator import OperatorAuthorizationError

from kestrel_sovereign.visual_computer.runtime import VisualAction
from tests.unit.visual_computer.test_feature_destination_3712 import (
    BOTH,
    NOT_GRANTED,
    RemoteAdapter,
    admitted_remote_session,
    bound,
    click,
    remote_intent,
)
from tests.unit.visual_computer.test_host import AUTH, path, serve_visual_hosts
from tests.unit.visual_computer.test_human_channel_destination_3712 import REFUSED, admitted, in_human_control, take_over


def withdraw_grant(runtime, monkeypatch):
    monkeypatch.setattr(runtime, "policy", replace(runtime.policy, permitted_locations=frozenset({"local"})))


@pytest.mark.asyncio
async def test_a_withdrawn_grant_refuses_a_new_acquisition(harness, monkeypatch):
    adapter = RemoteAdapter()
    async with serve_visual_hosts(harness, monkeypatch, adapter=adapter, permitted_locations=BOTH) as (client, agents, _):
        await admitted_remote_session(client)
        withdraw_grant(agents["kite"].features["VisualComputerFeature"].runtime, monkeypatch)
        response = await client.post(path()+"/requests", headers=AUTH, json=remote_intent() | {"request_id": "again"})
        assert response.status_code == 403, response.text
        assert response.json() == REFUSED
        assert adapter.acquires == 1


@pytest.mark.asyncio
async def test_a_withdrawn_grant_refuses_the_agents_use_of_an_active_session(harness, monkeypatch):
    adapter = RemoteAdapter()
    async with serve_visual_hosts(harness, monkeypatch, adapter=adapter, permitted_locations=BOTH) as (client, agents, _):
        feature = agents["kite"].features["VisualComputerFeature"]
        sid = await admitted_remote_session(client)
        frame = (await client.get(path()+f"/sessions/{sid}/observation", headers=AUTH)).json()["frame"]
        policy = feature.runtime.policy

        withdraw_grant(feature.runtime, monkeypatch)
        observed = await client.get(path()+f"/sessions/{sid}/observation", headers=AUTH)
        assert observed.status_code == 403, observed.text
        acted = await client.post(path()+f"/sessions/{sid}/actions", headers=AUTH, json=click(sid, frame, "refused"))
        assert acted.status_code == 403, acted.text
        assert adapter.effects == 0
        async with bound(feature) as context:
            with pytest.raises(OperatorAuthorizationError, match=NOT_GRANTED):
                async with feature.runtime.session_operation(context, sid, VisualAction.OBSERVE):
                    pytest.fail("inference observed a session whose location is no longer granted")

        # The same action with the grant restored: the refusals were the grant's.
        monkeypatch.setattr(feature.runtime, "policy", policy)
        acted = await client.post(path()+f"/sessions/{sid}/actions", headers=AUTH, json=click(sid, frame, "permitted"))
        assert acted.status_code == 200, acted.text
        assert adapter.effects == 1


@pytest.mark.asyncio
async def test_a_withdrawn_grant_refuses_workspace_transfer_but_not_stop_or_release(harness, monkeypatch):
    adapter = RemoteAdapter()
    async with serve_visual_hosts(harness, monkeypatch, adapter=adapter, permitted_locations=BOTH) as (client, agents, _):
        feature = agents["kite"].features["VisualComputerFeature"]
        sid = await admitted_remote_session(client)
        withdraw_grant(feature.runtime, monkeypatch)
        stop = {"request_id": "pause", "session_id": sid, "expected_control_epoch": 0, "operation": "pause"}
        stopped = await client.post(path()+f"/sessions/{sid}/stop", headers=AUTH, json=stop)
        assert stopped.json() == {"session_id": sid, "stopped": True}, stopped.text
        async with bound(feature) as context:
            with pytest.raises(OperatorAuthorizationError, match=NOT_GRANTED):
                async with feature.runtime.session_operation(context, sid):
                    pytest.fail("a workspace transfer used a session whose location is no longer granted")
        assert (await client.post(path()+f"/sessions/{sid}/release", headers=AUTH)).json()["released"] is True


@pytest.mark.asyncio
async def test_a_withdrawn_grant_refuses_the_human_channel_but_not_takeover(harness, monkeypatch):
    async with admitted(harness, monkeypatch, "remote") as s:
        runtime = s.agent.features["VisualComputerFeature"].runtime
        await in_human_control(s)
        withdraw_grant(runtime, monkeypatch)
        viewed = await s.client.get(s.human+"/observation", headers=AUTH)
        assert viewed.status_code == 403, viewed.text
        assert viewed.json() == REFUSED
        assert s.extension.lease.state == "revoked"
        again = {"request_id": "again", "session_id": s.sid, "expected_control_epoch": 1, "operation": "takeover"}
        assert (await s.client.post(s.base+"/takeover", headers=AUTH, json=again)).status_code == 200
        assert (await s.client.post(s.human.removesuffix("/control")+"/again", headers=AUTH)).status_code == 403


@pytest.mark.asyncio
async def test_a_withdrawn_grant_still_lets_a_session_be_taken_over_before_any_channel(harness, monkeypatch):
    async with admitted(harness, monkeypatch, "remote") as s:
        withdraw_grant(s.agent.features["VisualComputerFeature"].runtime, monkeypatch)
        taken = await take_over(s)
        assert taken.status_code == 200, taken.text
        assert taken.json()["controller"] == "human"
