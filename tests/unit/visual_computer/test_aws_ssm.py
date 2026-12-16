import asyncio
from base64 import b64encode
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import json
from pathlib import Path
import ssl

import pytest
from pydantic import SecretStr
from kestrel_sdk.computer_use import ComputerSession, EnvironmentLease, EnvironmentRequest, SessionRequest
from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown, ResourceScope, ResourceUnsupported

from kestrel_sovereign.visual_computer.aws_ec2_launch import (
    AwsEc2PilotWorker, PROFILE as AWS_PROFILE, PROVIDER, REGION,
)
from kestrel_sovereign.visual_computer.aws_ssm import (
    AwsSsmForward, AwsSsmTlsLane, AwsSsmWorkerEnrollment,
    PLUGIN_RESPONSE_ENV, SSM_DOCUMENT, STREAM_HOST,
)
from kestrel_sovereign.visual_computer.local_worker import _tls_material
from kestrel_sovereign.visual_computer.worker_broker import LaneRole, server_context
from kestrel_sovereign.visual_computer.worker_profile import DRIVER, PROFILE


@pytest.fixture
def original_request():
    now = datetime.now(UTC)
    return EnvironmentRequest(
        request_id="pilot-one", scope=ResourceScope(tenant_id="tenant", principal_id="owner", agent_id="kite"),
        provider_id=PROVIDER, profile_id=AWS_PROFILE, image="visual-worker@sha256:" + "5" * 64,
        surface="browser", required_capabilities=frozenset({"screenshot"}), location="remote", region=REGION,
        requested_at=now, expires_at=now + timedelta(minutes=5), idle_ttl_seconds=120,
        ready_timeout_seconds=30, max_hourly_cost_usd=Decimal("0.20"), max_total_cost_usd=Decimal("2.00"),
    )


@pytest.fixture
def original_worker(original_request):
    return AwsEc2PilotWorker(
        fleet_id="fleet-11111111-1111-1111-1111-111111111111",
        instance_id="i-" + "1" * 17, volume_id="vol-" + "2" * 17,
        interface_id="eni-" + "3" * 17, account_id="123456789012",
        ami_id="ami-" + "4" * 17, client_token=original_request.digest(),
        deadline=original_request.expires_at,
    )


def start_response(role):
    session_id = "pilot-" + role
    return {"SessionId": session_id, "StreamUrl": f"wss://{STREAM_HOST}/v1/data-channel/{session_id}?stream=input",
            "TokenValue": "test-stream-token"}


def test_native_ssm_request_has_only_original_target_and_fixed_ports(original_worker):
    botocore = pytest.importorskip("botocore.session")
    serializer = pytest.importorskip("botocore.serialize")
    service = botocore.get_session().get_service_model("ssm")
    serialize = serializer.create_serializer(service.metadata["protocol"]).serialize_to_request
    plan = AwsSsmForward(original_worker, "priority", 14441)
    assert json.loads(serialize(plan.start_parameters(), service.operation_model("StartSession"))["body"]) == {
        "Target": original_worker.instance_id, "DocumentName": SSM_DOCUMENT,
        "Parameters": {"portNumber": ["41402"], "localPortNumber": ["14441"]},
    }
    receipt = plan.accept_start(start_response("priority"))
    argv, env = receipt.plugin_invocation(Path("/usr/local/bin/session-manager-plugin"), profile="pilot")
    assert "test-stream-token" not in " ".join(argv)
    assert "test-stream-token" not in repr(receipt)
    assert argv[1] == PLUGIN_RESPONSE_ENV
    assert json.loads(env[PLUGIN_RESPONSE_ENV]) == start_response("priority")
    identity = receipt.identity
    assert "test-stream-token" not in repr(identity)
    assert json.loads(serialize(identity.termination_parameters(), service.operation_model("TerminateSession"))["body"]) == {
        "SessionId": "pilot-priority",
    }
    assert json.loads(serialize(identity.history_parameters(), service.operation_model("DescribeSessions"))["body"]) == {
        "State": "History", "Filters": [{"key": "SessionId", "value": "pilot-priority"}],
    }
    with pytest.raises(ResourceUnsupported, match="port plan"):
        AwsSsmForward(original_worker, "shell", 14441)


@pytest.mark.parametrize("url", [
    f"ws://{STREAM_HOST}/v1/data-channel/pilot-normal?stream=input",
    f"wss://{STREAM_HOST}.invalid/v1/data-channel/pilot-normal?stream=input",
    f"wss://{STREAM_HOST}/v1/data-channel/pilot-priority?stream=input",
    f"wss://{STREAM_HOST}:443/v1/data-channel/pilot-normal?stream=input",
    f"wss://{STREAM_HOST}/v1/data-channel/pilot-normal?stream=input&extra=1",
    f"wss://{STREAM_HOST}/v1/data-channel/pilot-normal?role=publish_subscribe&cell-number=1&cell-number=2",
    f"wss://{STREAM_HOST}/v1/data-channel/pilot-normal?role=publish_subscribe&cell-number=invalid",
])
def test_ssm_rejects_wrong_stream_origin_or_session(original_worker, url):
    plan = AwsSsmForward(original_worker, "normal", 14441)
    with pytest.raises(ResourceOutcomeUnknown, match="original SSM stream"):
        plan.accept_start(start_response("normal") | {"StreamUrl": url})


def test_ssm_accepts_cell_routed_native_response_with_long_opaque_token(original_worker):
    plan = AwsSsmForward(original_worker, "bootstrap", 14441)
    response = start_response("bootstrap")
    response["TokenValue"] = "x" * 796
    cell = b64encode(bytes([251, 255]) * 67).decode("ascii")
    assert len(cell) == 180 and set("+/=") <= set(cell)
    response["StreamUrl"] = (
        f"wss://{STREAM_HOST}/v1/data-channel/pilot-bootstrap?role=publish_subscribe&cell-number={cell}"
    )
    receipt = plan.accept_start(response)
    argv, env = receipt.plugin_invocation(Path("/usr/local/bin/session-manager-plugin"), profile="pilot")
    assert response["TokenValue"] not in " ".join(argv)
    assert json.loads(env[PLUGIN_RESPONSE_ENV]) == response
    with pytest.raises(ResourceOutcomeUnknown, match="start response"):
        plan.accept_start(response | {"TokenValue": "x" * 4097})


def online(worker):
    return {"InstanceInformationList": [{"InstanceId": worker.instance_id, "PlatformType": "Linux",
        "ResourceType": "EC2Instance", "PingStatus": "Online"}]}


def history(worker, lane, status="Terminated"):
    return {"Sessions": [{"SessionId": f"pilot-{lane}", "Target": worker.instance_id,
                          "DocumentName": SSM_DOCUMENT, "Status": status}]}


@asynccontextmanager
async def current_admission():
    yield lambda: None


@pytest.mark.asyncio
async def test_real_paired_mtls_and_original_retirement(original_worker, original_request):
    pytest.importorskip("kestrel_cloud_runpod.remote_worker_tls")
    worker = original_worker
    lease = EnvironmentLease(
        lease_id="aws-pilot", request_id=original_request.request_id, quote_id="original-quote",
        scope=original_request.scope, provider_id=PROVIDER, location="remote", state="pending",
        expires_at=worker.deadline, provider_resource_id=worker.instance_id,
    )
    session_request = SessionRequest(session_id="aws-browser-session", scope=lease.scope,
        lease_id=lease.lease_id, surface="browser", expires_at=lease.expires_at,
        required_capabilities=original_request.required_capabilities)
    session = ComputerSession(session_id=session_request.session_id, scope=lease.scope, lease_id=lease.lease_id,
        driver_id=DRIVER, surface="browser", state="ready", controller="agent",
        capabilities=session_request.required_capabilities, control_epoch=0, expires_at=lease.expires_at)
    answers = {"normal": session, "priority": session}
    credential = SecretStr("original-browser-credential")
    ca, client_pin, roles, clients = _tls_material(worker.deadline)
    server_configuration = {"profile": PROFILE, "identity": "1" * 64, "profile_sha256": "2" * 64,
        "browser_incarnation": "3" * 64, "broker_incarnation": "4" * 64,
        "expires_at": worker.deadline.isoformat(), "client_ca": ca, "client_sha256": client_pin, "roles": roles}
    servers = []
    forwarded = []
    observed = []
    probes = []
    pending_request = asyncio.Event()
    finish_request = asyncio.Event()

    async def handle_lane(reader, writer, role):
        try:
            peer = writer.get_extra_info("ssl_object").getpeercert(binary_form=True)
            assert peer
            line = await reader.readline()
            if line:
                if line.startswith(b"{"):
                    request = json.loads(line)
                    assert request["schema_version"] == 1 and request["operation"] == "status"
                    assert request["arguments"] == {
                        "scope": lease.scope.model_dump(mode="json"), "session_id": session.session_id,
                    }
                    assert request["secret"] == credential.get_secret_value()
                    probes.append(role)
                    response = {"schema_version": 1, "id": request["id"], "result": answers[role].model_dump(mode="json")}
                    writer.write(json.dumps(response).encode() + b"\n")
                else:
                    observed.append((role, line))
                    if line == b"pending\n":
                        pending_request.set()
                        await finish_request.wait()
                    writer.write(role.encode() + b"\n")
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    clock = lambda: datetime.now(UTC)

    def attach(lanes, *, accepted_lease=lease):
        return AwsSsmWorkerEnrollment(worker, lanes, request=original_request, lease=accepted_lease,
                                      management_node=online(worker), clock=clock)

    try:
        for lane_role in LaneRole:
            role = lane_role.value
            server = await asyncio.start_server(
                lambda read, write, role=role: handle_lane(read, write, role),
                "127.0.0.1", 0,
                ssl=server_context(server_configuration | {"roles": {role: roles[role]}}, lane_role),
            )
            servers.append(server)
            port = server.sockets[0].getsockname()[1]
            plan = AwsSsmForward(worker, role, port)
            forwarded.append(AwsSsmTlsLane(plan.accept_start(start_response(role)).identity,
                                           roles[role]["sha256"], clients[role]))
        lanes = tuple(forwarded)
        enrollment = attach(lanes)
        assert await enrollment.verify_browser(
            session_request, credential=credential, admission=current_admission,
        ) == session
        assert probes == ["normal", "priority"]
        answers["priority"] = session.model_copy(update={"control_epoch": 1})
        with pytest.raises(ResourceConflict, match="browser session differs"):
            await enrollment.verify_browser(session_request, credential=credential, admission=current_admission)
        answers["priority"] = session
        assert await enrollment.exchange("normal", b"observe\n", admission=current_admission()) == b"normal\n"
        assert await enrollment.exchange("priority", b"stop\n", admission=current_admission()) == b"priority\n"
        with pytest.raises(ResourceConflict, match="original environment lease"):
            attach(lanes, accepted_lease=lease.model_copy(update={"provider_resource_id": "i-" + "6" * 17}))
        for duplicate in (
            replace(lanes[1].forward, session_id=lanes[0].forward.session_id),
            replace(lanes[1].forward, plan=replace(lanes[1].forward.plan, local_port=lanes[0].forward.plan.local_port)),
        ):
            with pytest.raises(ResourceConflict, match="original EC2 custody"):
                attach((lanes[0], replace(lanes[1], forward=duplicate)))

        wrong_pin = (replace(lanes[0], certificate_sha256="f" * 64), lanes[1])
        untrusted = attach(wrong_pin)
        with pytest.raises(ResourceUnsupported, match="certificate does not match"):
            await untrusted.exchange("normal", b"untrusted\n", admission=current_admission())
        no_client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        no_client.minimum_version = ssl.TLSVersion.TLSv1_3
        no_client.load_verify_locations(cadata=ca)
        foreign_lane = (replace(lanes[0], client_context=no_client), lanes[1])
        foreign = attach(foreign_lane)
        with pytest.raises((ResourceUnsupported, ResourceOutcomeUnknown)):
            await foreign.exchange("normal", b"untrusted\n", admission=current_admission())

        pending = asyncio.create_task(enrollment.exchange("normal", b"pending\n", admission=current_admission()))
        await asyncio.wait_for(pending_request.wait(), timeout=3)
        assert enrollment.begin_retirement() == (lanes[0].forward, lanes[1].forward)
        with pytest.raises(ResourceConflict, match="fenced"):
            await enrollment.exchange("priority", b"late\n", admission=current_admission())
        retired = {
            "normal": history(worker, "normal"), "priority": history(worker, "priority"),
            "instances": {"Reservations": [{"OwnerId": worker.account_id, "Instances": [{
                "InstanceId": worker.instance_id, "ImageId": worker.ami_id, "State": {"Name": "terminated"},
                "Tags": [{"Key": "KestrelVisualPilot", "Value": worker.client_token}],
            }]}]},
            "volumes": {"Volumes": []}, "interfaces": {"NetworkInterfaces": []},
        }
        with pytest.raises(ResourceOutcomeUnknown, match="work has not retired"):
            enrollment.require_retired(**retired)
        finish_request.set()
        with pytest.raises(ResourceOutcomeUnknown, match="delivery requires original-ID"):
            await pending
        with pytest.raises(ResourceOutcomeUnknown, match="tunnel retirement"):
            enrollment.require_retired(**(retired | {"priority": history(worker, "priority", "Connected")}))
        enrollment.require_retired(**retired)
        assert observed == [("normal", b"observe\n"), ("priority", b"stop\n"), ("normal", b"pending\n")]
    finally:
        finish_request.set()
        for server in servers:
            server.close()
        for server in servers:
            await server.wait_closed()
