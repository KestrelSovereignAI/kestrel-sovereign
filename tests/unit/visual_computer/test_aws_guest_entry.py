import asyncio
import base64
from datetime import UTC, datetime
import json
import os
from dataclasses import replace
import secrets
import sys

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from pydantic import SecretStr
import pytest
from kestrel_sdk.computer_use import EnvironmentLease, SessionRequest

from kestrel_sovereign.visual_computer.aws_ec2_launch import PROVIDER
from kestrel_sovereign.visual_computer.aws_guest import GuestBrokerCertificates
from kestrel_sovereign.visual_computer.aws_guest_channel import enrolled_guest
from kestrel_sovereign.visual_computer.aws_guest_entry import (
    MAX_FRAME, RETIRE_FRAME, GuestConfiguration, GuestEnrollment, _appliance_configuration,
    open_enrollment, seal_enrollment,
)
from kestrel_sovereign.visual_computer.aws_ssm import AwsSsmForward, AwsSsmTlsLane, AwsSsmWorkerEnrollment
from kestrel_sovereign.visual_computer.local_worker import _tls_material
from kestrel_sovereign.visual_computer.worker_broker import LaneRole
from tests.unit.visual_computer.test_aws_guest_bootstrap import current_admission
from tests.unit.visual_computer.test_aws_ssm import (
    online,
    original_request as original_request,
    original_worker as original_worker,
    start_response,
)


def pending_enrollment(worker, request):
    lease = EnvironmentLease(lease_id="sealed-guest", request_id=request.request_id, quote_id="original-quote",
        scope=request.scope, provider_id=PROVIDER, location="remote", state="pending",
        expires_at=worker.deadline, provider_resource_id=worker.instance_id)
    session = SessionRequest(session_id="sealed-guest-browser", scope=lease.scope, lease_id=lease.lease_id,
        surface="browser", expires_at=lease.expires_at, required_capabilities=request.required_capabilities)
    ca, pin, roles, contexts = _tls_material(session.expires_at)
    data = GuestEnrollment(worker=worker, request=request, lease=lease, session=session,
        credential=SecretStr(secrets.token_hex(32)), certificates=GuestBrokerCertificates(ca, pin, roles))
    return data, contexts


def test_enrollment_is_signed_and_sealed_to_one_guest(original_worker, original_request):
    guest = X25519PrivateKey.generate()
    signer = Ed25519PrivateKey.generate()
    hello = json.dumps({"schema_version": 1, "guest_key": base64.b64encode(
        guest.public_key().public_bytes_raw()).decode("ascii")}).encode()
    payload, _ = pending_enrollment(original_worker, original_request)
    frame = seal_enrollment(hello, payload, signer)
    assert payload.credential.get_secret_value().encode() not in frame
    assert open_enrollment(frame, guest, signer.public_key()) == payload
    with pytest.raises(InvalidSignature):
        open_enrollment(frame, X25519PrivateKey.generate(), signer.public_key())
    with pytest.raises(InvalidSignature):
        open_enrollment(frame, guest, Ed25519PrivateKey.generate().public_key())


def test_launched_guest_requires_root_owned_signer_and_exact_image_facts(tmp_path):
    root = tmp_path / "appliance"
    private = tmp_path / "run"
    root.mkdir()
    private.mkdir()
    images = {role: {"oci_index_digest": "sha256:" + index * 64,
                     "loaded_arm64_config_digest": "sha256:" + config * 64}
              for role, index, config in (("browser", "1", "2"), ("broker", "3", "4"))}
    (root / "image-facts.json").write_text(json.dumps(images))
    signer = Ed25519PrivateKey.generate()
    key = base64.b64encode(signer.public_key().public_bytes_raw()).decode("ascii")
    trusted_key = private / "enrollment-signer.pub"
    trusted_key.write_text(key + "\n")
    trusted_key.chmod(0o600)
    settings = _appliance_configuration(root, private)
    assert settings.approved_browser_image == "kestrel-visual-browser@sha256:" + "1" * 64
    assert settings.browser_image == "kestrel-visual-browser@sha256:" + "2" * 64
    assert settings.broker_image == "kestrel-visual-broker@sha256:" + "4" * 64
    assert settings.signer_public_key == key
    trusted_key.chmod(0o622)
    with pytest.raises(ValueError, match="owner differs"):
        _appliance_configuration(root, private)


@pytest.mark.asyncio
async def test_enrollment_host_requests_retirement_before_closing_the_socket(original_worker, original_request):
    signer = Ed25519PrivateKey.generate()
    enrollment, _ = pending_enrollment(original_worker, original_request)
    processed = asyncio.get_running_loop().create_future()

    async def receive(reader, writer):
        try:
            guest = X25519PrivateKey.generate()
            challenge = json.dumps({"schema_version": 1, "guest_key": base64.b64encode(
                guest.public_key().public_bytes_raw()).decode("ascii")}).encode()
            writer.write(challenge + b"\n")
            await writer.drain()
            assert open_enrollment(await reader.readline(), guest, signer.public_key()) == enrollment
            writer.write(b'{"schema_version":1,"ready":true}\n')
            await writer.drain()
            assert await reader.readline() == RETIRE_FRAME
            writer.write(b'{"schema_version":1,"retired":true}\n')
            await writer.drain()
            processed.set_result(True)
        except Exception as error:
            processed.set_exception(error)
        finally:
            writer.close()
            await writer.wait_closed()

    async with await asyncio.start_server(receive, "127.0.0.1", 0, limit=MAX_FRAME) as server:
        port = server.sockets[0].getsockname()[1]
        forward = AwsSsmForward(original_worker, "bootstrap", port).accept_start(start_response("bootstrap"))
        async with enrolled_guest(forward.identity, enrollment, signer, current=lambda: None):
            assert not processed.done()
        assert await processed


@pytest.mark.asyncio
async def test_one_shot_guest_entrypoint_is_operational(tmp_path, original_worker, original_request):
    browser = os.environ.get("KESTREL_WORKSPACE_TEST_BROWSER_IMAGE")
    broker = os.environ.get("KESTREL_WORKSPACE_TEST_BROKER_IMAGE")
    socket = os.environ.get("KESTREL_WORKSPACE_TEST_DOCKER_SOCKET")
    if not (browser and broker and socket):
        pytest.skip("requires explicit ARM64 appliance images and a local Docker daemon")
    signer = Ed25519PrivateKey.generate()
    request = original_request.model_copy(update={"image": browser})
    worker = replace(original_worker, client_token=request.digest())
    enrollment, contexts = pending_enrollment(worker, request)
    settings = GuestConfiguration(docker_socket=socket, claim_file=str(tmp_path / "claim"),
        approved_browser_image=browser, browser_image=browser, broker_image=broker,
        signer_public_key=base64.b64encode(signer.public_key().public_bytes_raw()).decode("ascii"))
    config = tmp_path / "guest.json"
    config.write_text(settings.model_dump_json())
    process = await asyncio.create_subprocess_exec(sys.executable, "-B", "-m",
        "kestrel_sovereign.visual_computer.aws_guest_entry", str(config), stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    try:
        challenge = await asyncio.wait_for(process.stdout.readline(), timeout=10)
        process.stdin.write(seal_enrollment(challenge, enrollment, signer))
        await process.stdin.drain()
        ready = await asyncio.wait_for(process.stdout.readline(), timeout=65)
        assert json.loads(ready) == {"schema_version": 1, "ready": True}
        lanes = tuple(AwsSsmTlsLane(
            AwsSsmForward(worker, role.value, role.port).accept_start(start_response(role.value)).identity,
            enrollment.certificates.roles[role.value]["sha256"], contexts[role.value],
        ) for role in LaneRole)
        transport = AwsSsmWorkerEnrollment(worker, lanes, request=request, lease=enrollment.lease,
            management_node=online(worker), clock=lambda: datetime.now(UTC))
        result = await transport.verify_browser(enrollment.session, credential=enrollment.credential,
                                                admission=current_admission)
        assert result.session_id == enrollment.session.session_id
        transport.begin_retirement()
    finally:
        process.stdin.close()
        try:
            async with asyncio.timeout(60):
                remaining = await process.stdout.read()
                await process.wait()
        except TimeoutError:
            process.kill()
            await process.wait()
            raise
    assert process.returncode == 0
    assert json.loads(remaining) == {"schema_version": 1, "retired": True}
