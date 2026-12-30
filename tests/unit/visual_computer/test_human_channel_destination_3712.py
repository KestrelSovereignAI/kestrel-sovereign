"""The human channel needs the session's location to be granted now (#3712, rv-3712-5).

Local-only is a policy on where data goes through this host, not on who is
driving. After an admitted remote session's location stops being granted
(here, processing leaves ``cloud``), manual view, manual input and lease
activation are refused, and a live lease is retired through the owned
fence-and-drain path before anything else reaches the remote machine.

Stop, takeover and release stay unconditioned by the destination: each only
reduces what the remote machine receives, and refusing one would strand a paid
remote machine. Handback keeps its check, so the agent does not get a remote
session back. Each of those is its own named test, so a "symmetry" change to
any one of them turns that test red.

Every case also runs on a local session, where nothing changes.
"""
import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
import json
from types import SimpleNamespace

import pytest
from kestrel_sdk.computer_use import ControlRequest
from kestrel_sdk.computer_use.human_control import HumanActionRequest
from kestrel_sdk.operator import OperatorAuthorizationError
from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown

from kestrel_sovereign.visual_computer.human import HumanComputerRuntime
from kestrel_sovereign.visual_computer.runtime import VisualAction
from tests.unit.visual_computer.conftest import Adapter
from tests.unit.visual_computer.test_feature_destination_3712 import BOTH, PROCESSING_REFUSED, RemoteAdapter, bound
from tests.unit.visual_computer.test_host import AUTH, intent, path, serve_visual_hosts
from tests.unit.visual_computer.test_human import Extension

# (location, whether the human channel may still be used after leaving cloud)
LOCATIONS = [pytest.param("remote", False, id="remote"), pytest.param("local", True, id="local")]
REFUSED = {"error": {"code": "visual_access_denied"}}


@asynccontextmanager
async def admitted(harness, monkeypatch, location):
    """An admitted session at ``location``, under cloud processing, with the human channel enabled."""
    adapter = RemoteAdapter() if location == "remote" else Adapter()
    async with serve_visual_hosts(harness, monkeypatch, adapter=adapter, permitted_locations=BOTH) as (client, agents, _):
        agent = agents["kite"]
        runtime = agent.features["VisualComputerFeature"].runtime
        runtime.human = HumanComputerRuntime(runtime)
        extension = Extension(runtime)
        adapter.human_control = lambda: extension
        assert agent.privacy_config.processing == "cloud"
        response = await client.post(path()+"/requests", headers=AUTH, json=intent() | {"location": location})
        assert response.status_code == 200, response.text
        sid = response.json()["session_id"]
        yield SimpleNamespace(client=client, agent=agent, adapter=adapter, extension=extension, sid=sid,
                              base=path()+f"/sessions/{sid}", human=path()+f"/sessions/{sid}/human/control")


async def take_over(s):
    request = {"request_id": "takeover", "session_id": s.sid, "expected_control_epoch": 0, "operation": "takeover"}
    return await s.client.post(s.base+"/takeover", headers=AUTH, json=request)


async def open_channel(s):
    return await s.client.post(s.human, headers=AUTH)


async def in_human_control(s):
    """Take over and open the human channel while processing is cloud; return the lease."""
    assert (await take_over(s)).status_code == 200
    opened = await open_channel(s)
    assert opened.status_code == 200, opened.text
    assert s.extension.lease.state == "active"
    return opened.json()


@asynccontextmanager
async def settled(events, tasks):
    """On any exit, release every parked step and wait for the tasks, so a
    failing assertion cannot leave a request parked and hang the host's
    teardown."""
    try:
        yield
    finally:
        for event in events:
            event.set()
        if tasks:
            _, late = await asyncio.wait(tasks, timeout=5)
            for task in late:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def leave_cloud(s):
    s.agent.privacy_config.processing = "local"


def assert_outcome(response, permitted):
    if permitted:
        assert response.status_code == 200, response.text
    else:
        assert response.status_code == 403, response.text
        assert response.json() == REFUSED


@pytest.mark.asyncio
@pytest.mark.parametrize("location,permitted", LOCATIONS)
async def test_manual_view_needs_the_location_granted_now(harness, monkeypatch, location, permitted):
    async with admitted(harness, monkeypatch, location) as s:
        await in_human_control(s)
        assert (await s.client.get(s.human+"/observation", headers=AUTH)).status_code == 200
        seen = s.extension.frame
        leave_cloud(s)
        viewed = await s.client.get(s.human+"/observation", headers=AUTH)
        assert_outcome(viewed, permitted)
        assert (s.extension.frame is not seen) is permitted


@pytest.mark.asyncio
@pytest.mark.parametrize("location,permitted", LOCATIONS)
async def test_manual_input_needs_the_location_granted_now(harness, monkeypatch, location, permitted):
    async with admitted(harness, monkeypatch, location) as s:
        lease = await in_human_control(s)
        frame = (await s.client.get(s.human+"/observation", headers=AUTH)).json()["frame"]
        leave_cloud(s)
        typed = await s.client.post(s.human+"/actions", headers=AUTH, json=manual_input(s, lease, frame))
        assert_outcome(typed, permitted)
        assert "typed-after-leaving-cloud" not in typed.text
        assert s.extension.effects == (1 if permitted else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("location,permitted", LOCATIONS)
async def test_lease_activation_needs_the_location_granted_now(harness, monkeypatch, location, permitted):
    async with admitted(harness, monkeypatch, location) as s:
        assert (await take_over(s)).status_code == 200
        leave_cloud(s)
        assert_outcome(await open_channel(s), permitted)
        assert (s.extension.lease is not None) is permitted


@pytest.mark.asyncio
@pytest.mark.parametrize("location,permitted", LOCATIONS)
async def test_a_live_lease_is_retired_once_the_location_is_no_longer_granted(harness, monkeypatch, location, permitted):
    async with admitted(harness, monkeypatch, location) as s:
        await in_human_control(s)
        leave_cloud(s)
        assert_outcome(await s.client.get(s.human+"/observation", headers=AUTH), permitted)
        assert s.extension.lease.state == ("active" if permitted else "revoked")
        if not permitted:
            # Retired, not merely refused: restoring cloud does not revive it.
            s.agent.privacy_config.processing = "cloud"
            assert (await s.client.get(s.human+"/observation", headers=AUTH)).status_code == 409
            assert s.extension.lease.state == "revoked"
            # The way back the console names: a fresh takeover, then a new channel.
            request = {"request_id": "again", "session_id": s.sid, "expected_control_epoch": 1, "operation": "takeover"}
            assert (await s.client.post(s.base+"/takeover", headers=AUTH, json=request)).status_code == 200
            again = s.human.removesuffix("/control")+"/again"
            assert (await s.client.post(again, headers=AUTH)).status_code == 200
            assert (await s.client.get(again+"/observation", headers=AUTH)).status_code == 200
            assert s.extension.lease.state == "active"


@pytest.mark.asyncio
@pytest.mark.parametrize("location,permitted", LOCATIONS)
async def test_stop_never_checks_the_destination(harness, monkeypatch, location, permitted):
    async with admitted(harness, monkeypatch, location) as s:
        leave_cloud(s)
        stop = {"request_id": "stop", "session_id": s.sid, "expected_control_epoch": 0, "operation": "pause"}
        stopped = await s.client.post(s.base+"/stop", headers=AUTH, json=stop)
        assert stopped.json() == {"session_id": s.sid, "stopped": True}, stopped.text


@pytest.mark.asyncio
@pytest.mark.parametrize("location,permitted", LOCATIONS)
async def test_takeover_never_checks_the_destination(harness, monkeypatch, location, permitted):
    async with admitted(harness, monkeypatch, location) as s:
        leave_cloud(s)
        taken = await take_over(s)
        assert taken.status_code == 200, taken.text
        assert taken.json()["controller"] == "human" and taken.json()["control_epoch"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("location,permitted", LOCATIONS)
async def test_release_never_checks_the_destination(harness, monkeypatch, location, permitted):
    async with admitted(harness, monkeypatch, location) as s:
        await in_human_control(s)
        leave_cloud(s)
        released = await s.client.post(s.base+"/release", headers=AUTH)
        assert released.json()["released"] is True, released.text


@pytest.mark.asyncio
@pytest.mark.parametrize("location,permitted", LOCATIONS)
async def test_handback_needs_the_location_granted_now(harness, monkeypatch, location, permitted):
    async with admitted(harness, monkeypatch, location) as s:
        await in_human_control(s)
        leave_cloud(s)
        request = {"request_id": "handback", "session_id": s.sid, "expected_control_epoch": 1, "operation": "resume",
                   "share_screen": True}
        assert_outcome(await s.client.post(s.base+"/handback", headers=AUTH, json=request), permitted)
        # The status alone does not show it: a later step of handback refuses
        # too, after the session would already have gone back to the agent.
        session = (await s.client.get(s.base, headers=AUTH)).json()["session"]
        if permitted:
            assert (session["controller"], session["control_epoch"]) == ("agent", 2)
        else:
            assert (session["controller"], session["control_epoch"], session["state"]) == ("human", 1, "paused")


def manual_input(s, lease, frame, action_id="manual"):
    return {"control_id": "control", "consumer_id": lease["request"]["consumer_id"], "action": {
        "action_id": action_id, "session_id": s.sid, "observation_id": frame["observation_id"], "control_epoch": 1,
        "not_after": (datetime.now(UTC)+timedelta(seconds=5)).isoformat(),
        "action": {"kind": "type", "text": "typed-after-leaving-cloud"}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("location,permitted", LOCATIONS)
@pytest.mark.parametrize("operation", ["open", "observe", "act"])
async def test_each_human_operation_checks_the_location_itself(harness, monkeypatch, location, permitted, operation):
    """Every human route passes the delivery gate first, so over HTTP one
    method's own check is never the one that refuses. These call the runtime
    methods directly: each must refuse by itself."""
    async with admitted(harness, monkeypatch, location) as s:
        human = s.agent.features["VisualComputerFeature"].runtime.human
        if operation == "open":
            assert (await take_over(s)).status_code == 200
        else:
            lease = await in_human_control(s)
            frame = (await s.client.get(s.human+"/observation", headers=AUTH)).json()["frame"]
        leave_cloud(s)
        async with bound(s.agent.features["VisualComputerFeature"]) as context:
            call = {"open": lambda: human.open(context, s.sid, "control"),
                    "observe": lambda: human.observe(context, s.sid, "control"),
                    "act": lambda: human.act(context, s.sid, "control", HumanActionRequest.model_validate_json(
                        json.dumps(manual_input(s, lease, frame))))}[operation]
            if permitted:
                await call()
            else:
                with pytest.raises(OperatorAuthorizationError, match=PROCESSING_REFUSED):
                    await call()
        assert s.extension.effects == (1 if permitted and operation == "act" else 0)
        if operation != "open":
            # The live lease is retired at this entry too, not only at delivery's.
            assert s.extension.lease.state == ("active" if permitted else "revoked")


@pytest.mark.asyncio
@pytest.mark.parametrize("location,permitted", LOCATIONS)
@pytest.mark.parametrize("operation", ["observe", "act"])
async def test_leaving_cloud_during_a_manual_operation_stops_it_before_the_machine(harness, monkeypatch, location, permitted, operation):
    """Not a preflight only: processing leaves cloud after the operation's
    entry, just before the driver's own guard, and the guard refuses."""
    async with admitted(harness, monkeypatch, location) as s:
        lease = await in_human_control(s)
        frame = (await s.client.get(s.human+"/observation", headers=AUTH)).json()["frame"]
        seen = s.extension.frame

        async def leave_cloud_in_flight():
            s.extension.before = None
            leave_cloud(s)

        s.extension.before = leave_cloud_in_flight
        if operation == "observe":
            response = await s.client.get(s.human+"/observation", headers=AUTH)
        else:
            response = await s.client.post(s.human+"/actions", headers=AUTH, json=manual_input(s, lease, frame, "in-flight"))
        assert s.agent.privacy_config.processing == "local", "the in-flight hook did not run"
        assert_outcome(response, permitted)
        assert "typed-after-leaving-cloud" not in response.text
        assert (s.extension.frame is not seen) is (permitted and operation == "observe")
        assert s.extension.effects == (1 if permitted and operation == "act" else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["delivery", "operation"])
async def test_a_refusal_leaves_the_retirement_to_a_stop_that_fenced_first(harness, monkeypatch, entry):
    """A refused view retires the lease only if nothing fenced the session
    after the view read it. Here a Stop fences while the view is between its
    read and its refusal, and is part-way through retiring the lease itself
    when the view is refused. Retiring it again would fence the session again,
    and the Stop would fail as superseded. Each entry passes the serial it
    read: ``delivery`` over HTTP, ``_operation`` by a direct call."""
    async with admitted(harness, monkeypatch, "remote") as s:
        await in_human_control(s)
        leave_cloud(s)
        runtime = s.agent.features["VisualComputerFeature"].runtime
        human = runtime.human
        view_parked, view_go, stop_parked, stop_go = (asyncio.Event() for _ in range(4))
        read_record, reads = human._record, 0

        async def parked_read(*args, **kwargs):
            # The first read is the view's, after it read the session and its
            # serial and before it is refused; the second is the Stop's own
            # retirement, after the Stop fenced and read the serial again.
            nonlocal reads
            reads += 1
            if reads == 1:
                view_parked.set()
                await view_go.wait()
            elif reads == 2:
                stop_parked.set()
                await stop_go.wait()
            return await read_record(*args, **kwargs)

        monkeypatch.setattr(human, "_record", parked_read)
        stop = ControlRequest(request_id="stop", session_id=s.sid, expected_control_epoch=1, operation="pause")
        tasks = []
        async with bound(s.agent.features["VisualComputerFeature"]) as context, settled([view_go, stop_go], tasks):
            if entry == "delivery":
                view = asyncio.create_task(s.client.get(s.human+"/observation", headers=AUTH))
            else:
                view = asyncio.create_task(human.observe(context, s.sid, "control"))
            tasks.append(view)
            await asyncio.wait_for(view_parked.wait(), 5)
            stopping = asyncio.create_task(runtime.control(context, s.sid, stop, action=VisualAction.STOP))
            tasks.append(stopping)
            await asyncio.wait_for(stop_parked.wait(), 5)
            view_go.set()
            if entry == "delivery":
                assert_outcome(await asyncio.wait_for(view, 5), False)
            else:
                with pytest.raises(OperatorAuthorizationError, match=PROCESSING_REFUSED):
                    await asyncio.wait_for(view, 5)
            assert s.extension.lease.state == "active", "the refusal retired the lease the Stop is retiring"
            stop_go.set()
            session = await asyncio.wait_for(stopping, 5)
        assert (session.state, session.controller) == ("paused", "none")
        assert s.extension.lease.state == "revoked"


@pytest.mark.asyncio
async def test_a_stop_racing_a_refusal_it_cannot_see_still_ends_stopped(harness, monkeypatch):
    """The window the guard cannot see: the view reads the control serial
    after a Stop has fenced, but before the Stop has recorded itself, so both
    retire the lease. The Stop may then fail as superseded, but the session is
    never left half stopped: one retry of the same Stop completes it."""
    async with admitted(harness, monkeypatch, "remote") as s:
        await in_human_control(s)
        leave_cloud(s)
        runtime = s.agent.features["VisualComputerFeature"].runtime
        human = runtime.human
        stop_parked, stop_go = asyncio.Event(), asyncio.Event()
        read_record = human._record
        park_next_read = True

        async def parked_read(*args, **kwargs):
            nonlocal park_next_read
            if park_next_read:
                park_next_read = False
                stop_parked.set()
                await stop_go.wait()
            return await read_record(*args, **kwargs)

        monkeypatch.setattr(human, "_record", parked_read)
        stop = ControlRequest(request_id="stop", session_id=s.sid, expected_control_epoch=1, operation="pause")
        tasks = []
        async with bound(s.agent.features["VisualComputerFeature"]) as context, settled([stop_go], tasks):
            stopping = asyncio.create_task(runtime.control(context, s.sid, stop, action=VisualAction.STOP))
            tasks.append(stopping)
            await asyncio.wait_for(stop_parked.wait(), 5)
            with pytest.raises(OperatorAuthorizationError, match=PROCESSING_REFUSED):
                await human.observe(context, s.sid, "control")
            assert s.extension.lease.state == "revoked"
            stop_go.set()
            try:
                session = await asyncio.wait_for(stopping, 5)
            except ResourceConflict as superseded:
                assert "superseded" in str(superseded)
                session = await runtime.control(context, s.sid, stop, action=VisualAction.STOP)
        assert (session.state, session.controller) == ("paused", "none")


@pytest.mark.asyncio
async def test_a_refusal_during_a_release_does_not_fence_it(harness, monkeypatch):
    """Once a release has begun, the channel is no longer open, and a refused
    view leaves the session to the release: it records no retirement and does
    not fence the session again."""
    async with admitted(harness, monkeypatch, "remote") as s:
        await in_human_control(s)
        s.adapter.unknown_release = True
        released = await s.client.post(s.base+"/release", headers=AUTH)
        assert released.status_code != 200, released.text
        runtime = s.agent.features["VisualComputerFeature"].runtime
        assert (await s.client.get(s.base, headers=AUTH)).json()["phase"] == "releasing"
        leave_cloud(s)
        serials = dict(runtime._control_serials)
        assert_outcome(await s.client.get(s.human+"/observation", headers=AUTH), False)
        assert runtime._control_serials == serials


@pytest.mark.asyncio
async def test_a_failed_retirement_keeps_the_refusal_and_the_next_refusal_retries_it(harness, monkeypatch):
    """The caller is told the location is not granted even when retiring the
    lease fails, and the retirement it recorded is finished by the next
    refused use, not left half done."""
    async with admitted(harness, monkeypatch, "remote") as s:
        await in_human_control(s)
        leave_cloud(s)
        revoke = s.extension.revoke

        async def lost(session, request):
            s.extension.revoke = revoke
            raise ResourceOutcomeUnknown("revocation acknowledgement lost")

        s.extension.revoke = lost
        assert_outcome(await s.client.get(s.human+"/observation", headers=AUTH), False)
        assert s.extension.revoke is revoke, "the retirement never reached the machine"
        assert s.extension.lease.state == "active"
        assert_outcome(await s.client.get(s.human+"/observation", headers=AUTH), False)
        assert s.extension.lease.state == "revoked"


@pytest.mark.asyncio
async def test_a_refusal_naming_another_control_id_retires_the_live_lease(harness, monkeypatch):
    """The lease retired is the session's current one, not the one the
    request's control ID names."""
    async with admitted(harness, monkeypatch, "remote") as s:
        await in_human_control(s)
        leave_cloud(s)
        other = s.human.removesuffix("/control")+"/other"
        assert_outcome(await s.client.get(other+"/observation", headers=AUTH), False)
        assert s.extension.lease.state == "revoked"


@pytest.mark.asyncio
async def test_status_reads_still_reach_the_machine(harness, monkeypatch):
    """The boundary the architecture doc states: the channel's status, and the
    status of a manual input whose outcome was not recorded, are metadata
    reads, never a frame or input, and they still go to the remote machine
    after its location stops being granted. Refusing them too would be a
    change to that doc, not a silent one here.

    rv-3712-9 permits these reads on three conditions, each pinned here: the
    request carries only what the machine already holds (9a), the response
    carries no frame, screen content or input text (9b), and a read never
    sends or re-sends an input (9c)."""
    async with admitted(harness, monkeypatch, "remote") as s:
        lease = await in_human_control(s)
        frame = (await s.client.get(s.human+"/observation", headers=AUTH)).json()["frame"]
        act = s.extension.act
        sent = []

        async def unacknowledged(*args):
            sent.append(args)
            await act(*args)
            raise ResourceOutcomeUnknown("input acknowledgement lost")

        s.extension.act = unacknowledged
        typed_input = manual_input(s, lease, frame)
        typed = await s.client.post(s.human+"/actions", headers=AUTH, json=typed_input)
        assert typed.status_code != 200 and s.extension.effects == 1, typed.text
        (session, _, _), = sent
        leave_cloud(s)
        reached = []
        for name in ("status", "action_status"):
            async def counted(*args, _method=getattr(s.extension, name), _name=name):
                reached.append((_name, args))
                return await _method(*args)
            setattr(s.extension, name, counted)
        status = await s.client.get(s.human, headers=AUTH)
        assert status.status_code == 200, status.text
        settled = await s.client.get(s.human+"/actions/manual", headers=AUTH)
        assert settled.status_code == 200, settled.text
        assert [name for name, _ in reached] == ["status", "action_status"]
        # 9a: each argument is one the machine issued or already accepted: its
        # own session, the channel request it accepted at open, the lease it
        # returned, and the ID of the input it received.
        (_, status_args), (_, action_args) = reached
        assert status_args == (session, s.extension.lease.request)
        assert action_args == (session, s.extension.lease, "manual")
        assert "manual" in s.extension.receipts
        # 9b: no frame, screen content or input text comes back. The receipt
        # names the frame's ID, an identifier the machine issued.
        for body in (status.text, settled.text):
            for withheld in ('"frame"', '"image_base64"', '"observation"', '"text"',
                             typed_input["action"]["action"]["text"]):
                assert withheld not in body
        # 9c: neither read sent an input, nor re-sent the one in doubt.
        assert len(sent) == 1 and s.extension.effects == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("location,permitted", LOCATIONS)
async def test_the_session_stays_visible_and_says_its_location_is_not_granted(harness, monkeypatch, location, permitted):
    """rv-3712-5 condition 5: not a state that looks like a working takeover
    and refuses every use. The console turns this fact into the two ways out."""
    async with admitted(harness, monkeypatch, location) as s:
        await in_human_control(s)
        assert (await s.client.get(s.base, headers=AUTH)).json()["destination_granted"] is True
        leave_cloud(s)
        assert (await s.client.get(s.human+"/observation", headers=AUTH)).status_code == (200 if permitted else 403)
        status = await s.client.get(s.base, headers=AUTH)
        assert status.status_code == 200, status.text
        assert status.json()["destination_granted"] is permitted
        session = status.json()["session"]
        assert (session["controller"], session["state"]) == ("human", "paused")


def test_the_granted_fact_is_read_only_by_status():
    """``_destination_granted`` turns a refusal into a bool for the status
    view. A bool is easy to branch on, so it must never become an
    authorization path: the only reader is ``status``, and every use still
    goes through ``_destination`` itself."""
    import ast
    from pathlib import Path
    import kestrel_sovereign

    readers = []
    for source in Path(kestrel_sovereign.__file__).parent.rglob("*.py"):
        tree = ast.parse(source.read_text(), filename=str(source))
        for function in ast.walk(tree):
            if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for node in ast.walk(function):
                    if isinstance(node, ast.Attribute) and node.attr == "_destination_granted":
                        readers.append((source.name, function.name))
    assert readers == [("runtime.py", "status")]
