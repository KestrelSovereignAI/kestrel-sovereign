"""Native botocore HTTPS requests against a loopback SSM service model."""

import asyncio
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, closing, contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from http.client import parse_headers
import hashlib
import json
import os
import secrets
import socket as sockets
import socketserver
import ssl
import sys
from threading import Thread

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from kestrel_sdk.computer_use import EnvironmentCapabilities, EnvironmentLease, EnvironmentQuote, SessionRequest
from kestrel_sdk.resources import ResourceConflict, ResourceNotFound, ResourceOutcomeUnknown
from pydantic import SecretStr
import pytest

from kestrel_sovereign.visual_computer.aws_ec2_launch import PROVIDER, REGION
from kestrel_sovereign.visual_computer.aws_guest import AwsGuestBootstrap, GuestBrokerCertificates
from kestrel_sovereign.visual_computer.aws_ssm import AwsSsmForward, AwsSsmTlsLane, AwsSsmWorkerEnrollment, SSM_ENDPOINT
from kestrel_sovereign.visual_computer.aws_ssm_custody import AwsSsmLaneState, AwsSsmLeaseLifecycle, AwsSsmLeaseState
from kestrel_sovereign.visual_computer.aws_ssm_plugin import AwsSsmPlugin
from kestrel_sovereign.visual_computer.local_worker import _tls_material
from kestrel_sovereign.visual_computer.repository import CustodyRecord
from kestrel_sovereign.visual_computer.runtime import VisualAction
from kestrel_sovereign.visual_computer.worker_profile import BROKER_PORTS, LocalWorkerProfile
from tests.unit.visual_computer.conftest import harness as harness
from tests.unit.visual_computer.test_aws_ssm import (
    history,
    online,
    original_request as original_request,
    original_worker as original_worker,
    start_response,
)


def test_guest_bootstrap_tunnel_keeps_its_own_durable_port_and_session(original_worker):
    normal, priority = (AwsSsmLaneState(local_port=port) for port in (14441, 14442))
    existing = AwsSsmLeaseState(worker=original_worker, lease_id="original",
                                normal=normal, priority=priority)
    original = existing.model_copy(update={"bootstrap": AwsSsmLaneState(local_port=14443)})
    original.require_successor(None, releasing=False)
    with pytest.raises(ResourceConflict, match="lane plan differs"):
        original.require_successor(existing, releasing=False)
    with pytest.raises(ResourceConflict, match="lane was never planned"):
        existing.lane("bootstrap")
    plan = AwsSsmForward(original_worker, "bootstrap", 14443)
    assert plan.start_parameters()["Parameters"] == {"portNumber": ["41403"], "localPortNumber": ["14443"]}
    starting = original.advance("bootstrap", state="starting")
    starting.require_successor(original, releasing=False)
    opened = starting.advance("bootstrap", state="open", session_id="pilot-bootstrap")
    opened.require_successor(starting, releasing=False)
    closing = opened.advance("bootstrap", state="closing")
    closing.require_successor(opened, releasing=True)
    closed = closing.advance("bootstrap", state="closed")
    closed.require_successor(closing, releasing=True)
    assert closed.lane("bootstrap").session_id == "pilot-bootstrap"


@contextmanager
def private_ssm_server(tmp_path, operation):
    host = f"ssm.{REGION}.amazonaws.com"
    private = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host)])
    now = datetime.now(UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
        .public_key(private.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1)).not_valid_after(now + timedelta(minutes=5))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(host)]), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(private, hashes.SHA256()))
    ca, key = tmp_path / "ssm-cert.pem", tmp_path / "ssm-key.pem"
    ca.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key.touch(mode=0o600)
    key.write_bytes(private.private_bytes(serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(ca, key)
    server_errors = []

    class Connect(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                assert self.rfile.readline().split()[:2] == [b"CONNECT", f"{host}:443".encode()]
                parse_headers(self.rfile)
                self.connection.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
                with tls.wrap_socket(self.connection, server_side=True) as outbound:
                    with outbound.makefile("rb") as incoming:
                        assert incoming.readline().startswith(b"POST / HTTP/")
                        headers = parse_headers(incoming)
                        assert headers["Host"] == host
                        assert headers["Authorization"].startswith("AWS4-HMAC-SHA256 ")
                        action = headers["X-Amz-Target"].removeprefix("AmazonSSM.")
                        data = json.loads(incoming.read(int(headers["Content-Length"])))
                        reply = json.dumps(operation(action, data)).encode()
                    outbound.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-amz-json-1.1\r\n"
                        + f"Content-Length: {len(reply)}\r\nConnection: close\r\n\r\n".encode() + reply)
            except Exception as error:
                server_errors.append(error)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Connect) as service:
        thread = Thread(target=service.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{service.server_address[1]}", str(ca)
        finally:
            service.shutdown()
            thread.join()
    assert not server_errors, server_errors


def local_forwarding_process(tmp_path):
    """A real loopback forwarding peer for the native subprocess boundary."""
    executable = tmp_path / "private-forward"
    executable.write_text(f"""#!{sys.executable}
import asyncio
import json
import os
import sys

receipt = json.loads(os.environ.pop(sys.argv[1]))
request = json.loads(sys.argv[5])
port = int(request['Parameters']['portNumber'][0])
local = int(request['Parameters']['localPortNumber'][0])
assert port in {{41401, 41402, 41403}}

async def bridge(client, upstream):
    try:
        while chunk := await client.read(65536):
            upstream.write(chunk)
            await upstream.drain()
    finally:
        upstream.close()

async def forward(reader, writer):
    origin, destination = await asyncio.open_connection('127.0.0.1', port)
    await asyncio.gather(bridge(reader, destination), bridge(origin, writer))

async def serve():
    server = await asyncio.start_server(forward, '127.0.0.1', local)
    print('Port ' + str(local) + ' opened for sessionId ' + receipt['SessionId'] + '.', flush=True)
    async with server:
        await server.serve_forever()

asyncio.run(serve())
""")
    executable.chmod(0o700)
    with ExitStack() as stack:
        ports = []
        for _ in range(2):
            listener = stack.enter_context(sockets.socket())
            listener.bind(("127.0.0.1", 0))
            ports.append(listener.getsockname()[1])
    return AwsSsmPlugin(executable, hashlib.sha256(executable.read_bytes()).hexdigest(), "offline"), tuple(ports)


@pytest.mark.asyncio
async def test_original_core_lease_journals_native_ssm_launch_and_teardown(
    harness, tmp_path, original_request, original_worker,
):
    get_session = pytest.importorskip("botocore.session").get_session
    config = pytest.importorskip("botocore.config").Config
    request, worker = original_request, original_worker
    socket = os.environ.get("KESTREL_WORKSPACE_TEST_DOCKER_SOCKET")
    browser = os.environ.get("KESTREL_WORKSPACE_TEST_BROWSER_IMAGE")
    broker = os.environ.get("KESTREL_WORKSPACE_TEST_BROKER_IMAGE")
    run_guest = bool(socket and browser and broker)
    plugin, ports = local_forwarding_process(tmp_path) if run_guest else (None, (14441, 14442))
    if run_guest:
        request = request.model_copy(update={"image": browser})
        worker = replace(worker, client_token=request.digest())
    quote = EnvironmentQuote(quote_id="issued-quote", request_id=request.request_id,
        request_sha256=request.digest(), provider_id=PROVIDER, scope=request.scope, location="remote",
        region=REGION, expires_at=request.expires_at, hourly_cost_usd=Decimal("0.10"),
        estimated_total_cost_usd=Decimal("0.20"), capabilities=EnvironmentCapabilities(
            provider_id=PROVIDER, location="remote", surfaces=frozenset({"browser"}),
            operations=request.required_capabilities))
    lease = EnvironmentLease(lease_id="aws-lease", request_id=request.request_id, quote_id=quote.quote_id,
        scope=request.scope, provider_id=PROVIDER, location="remote", state="pending",
        expires_at=worker.deadline, provider_resource_id=worker.instance_id)
    record = CustodyRecord(request=request, session_id="aws-lease-row", phase="leased", quote=quote, lease=lease)
    session = SessionRequest(session_id=record.session_id, scope=lease.scope, lease_id=lease.lease_id,
        surface="browser", expires_at=lease.expires_at, required_capabilities=request.required_capabilities)
    context = harness.context(agent=request.scope.agent_id)
    observed, terminated, visible = [], set(), set()
    loop = asyncio.get_running_loop()

    def ssm_model(action, data):
        durable = asyncio.run_coroutine_threadsafe(harness.repository.get(
            request.scope, request_id=request.request_id), loop).result(timeout=5)
        if action == "StartSession":
            role = {"41401": "normal", "41402": "priority"}[data["Parameters"]["portNumber"][0]]
            assert data["Target"] == worker.instance_id
            assert getattr(durable.aws_ssm, role).state == "starting"
            observed.append((action, role))
            return start_response(role)
        if action == "TerminateSession":
            role = data["SessionId"].removeprefix("pilot-")
            assert durable.phase == "releasing" and getattr(durable.aws_ssm, role).state == "closing"
            observed.append((action, role))
            terminated.add(role)
            return {"SessionId": data["SessionId"]}
        assert action == "DescribeSessions" and data["State"] == "History"
        role = data["Filters"][0]["value"].removeprefix("pilot-")
        assert role in terminated
        observed.append((action, role))
        return history(worker, role, "Terminated" if role in visible else "Connected")

    with private_ssm_server(tmp_path, ssm_model) as (proxy, ca):
        with closing(get_session().create_client("ssm", region_name=REGION, endpoint_url=SSM_ENDPOINT,
                aws_access_key_id="offline-test-key", aws_secret_access_key="offline-test-secret",
                verify=ca, config=config(proxies={"https": proxy}, retries={"total_max_attempts": 1}))) as client:
            lifecycle = AwsSsmLeaseLifecycle(harness.repository, client, plugin=plugin)
            with harness.bind(context):
                async with AsyncExitStack() as guest_exit:
                    native = enrollment = None
                    async with harness.runtime.operation(context, VisualAction.ADMIT) as check:
                        await harness.repository.admit(request.scope, record, check)
                        normal, priority = ports
                        await lifecycle.prepare(record, worker, normal=normal, priority=priority, current=check)
                        opens = {}
                        for role in ("normal", "priority"):
                            if run_guest:
                                identity = await lifecycle.open_forward(record, role, current=check)
                            else:
                                result = await lifecycle.start(record, role, current=check)
                                identity = result.identity
                            assert identity.session_id == f"pilot-{role}"
                            opens[role] = identity
                        with pytest.raises(ResourceConflict):
                            await lifecycle.start(record, "normal", current=check)
                        if run_guest:
                            profile = LocalWorkerProfile(browser, broker, fixed_loopback_ports=True)
                            guest = AwsGuestBootstrap(docker_socket=socket, profile=profile,
                                claim_file=tmp_path / "guest-claim")
                            credential = SecretStr(secrets.token_hex(32))
                            ca_pem, pin, roles, contexts = _tls_material(session.expires_at)
                            native = await guest_exit.enter_async_context(guest.run(worker, request, lease, session,
                                credential=credential, certificates=GuestBrokerCertificates(ca_pem, pin, roles), current=check))
                            original_ids = tuple(native.containers.values())
                            lanes = tuple(AwsSsmTlsLane(opens[role], roles[role]["sha256"], contexts[role])
                                          for role in ("normal", "priority"))
                            enrollment = AwsSsmWorkerEnrollment(worker, lanes, request=request, lease=lease,
                                management_node=online(worker), clock=lambda: datetime.now(UTC))

                            @asynccontextmanager
                            async def admission():
                                yield check

                            opened = await enrollment.verify_browser(session, credential=credential, admission=admission)
                            assert opened.state == "ready" and opened.session_id == record.session_id
                            await lifecycle.attach(record, enrollment, current=check)
                            assert native._broker_endpoints == BROKER_PORTS
                            children = [forward._process for forward in lifecycle._plugins.values()]
                            assert len(children) == 2 and all(child.returncode is None for child in children)
                    async with harness.runtime.operation(context, VisualAction.RELEASE) as check:
                        record = await harness.repository.get(request.scope, request_id=request.request_id, guard=check)
                        assert record.aws_ssm.normal.session_id == "pilot-normal"
                        assert "test-stream-token" not in record.aws_ssm.model_dump_json()
                        await harness.runtime._begin_release(request.scope, record, check)
                        with pytest.raises(ResourceOutcomeUnknown, match="tunnel retirement"):
                            await lifecycle.close(record, "normal", current=check)
                        if enrollment is not None:
                            enrollment.require_drained()
                            await guest_exit.aclose()
                            for cid in original_ids:
                                with pytest.raises(ResourceNotFound):
                                    await native.boundary.inspect(cid)
                        visible.update(("normal", "priority"))
                        await lifecycle.close(record, "normal", current=check)
                        await lifecycle.close(record, "priority", current=check)
                        if run_guest:
                            assert not lifecycle._plugins and all(child.returncode is not None for child in children)
                        terminal_lease = lease.model_copy(update={"state": "released", "released_at": datetime.now(UTC)})
                        premature = record.model_copy(update={"phase": "released", "lease": terminal_lease})
                        with pytest.raises(ResourceConflict, match="retirement receipts"):
                            await harness.repository.save(request.scope, premature, check)
                        instances = {"Reservations": [{"OwnerId": worker.account_id, "Instances": [{
                            "InstanceId": worker.instance_id, "ImageId": worker.ami_id,
                            "State": {"Name": "terminated"},
                            "Tags": [{"Key": "KestrelVisualPilot", "Value": worker.client_token}],
                        }]}]}
                        with pytest.raises(ResourceOutcomeUnknown, match="attachment retirement"):
                            await lifecycle.finish(record, instances=instances, interfaces={"NetworkInterfaces": []},
                                                   volumes={"Volumes": [{"VolumeId": worker.volume_id}]}, current=check)
                        await lifecycle.finish(record, instances=instances, interfaces={"NetworkInterfaces": []},
                                               volumes={"Volumes": []}, current=check)
                        record.phase, record.lease = "released", terminal_lease
                        await harness.repository.save(request.scope, record, check)
    final = await harness.repository.get(request.scope, request_id=request.request_id)
    assert final.phase == "released" and final.aws_ssm.retired
    assert observed == [
        ("StartSession", "normal"), ("StartSession", "priority"),
        ("TerminateSession", "normal"), ("DescribeSessions", "normal"), ("DescribeSessions", "normal"),
        ("TerminateSession", "priority"), ("DescribeSessions", "priority"),
    ]
