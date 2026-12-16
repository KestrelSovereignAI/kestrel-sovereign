"""Opt-in native Docker boot of the AWS guest's fixed worker pair."""

from contextlib import ExitStack, asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
import os
import secrets
import socket

from pydantic import SecretStr
import pytest
from kestrel_sdk.computer_use import EnvironmentLease, SessionRequest
from kestrel_sdk.resources import ResourceConflict, ResourceNotFound

from kestrel_sovereign.visual_computer.aws_ec2_launch import PROVIDER
from kestrel_sovereign.visual_computer.aws_guest import AwsGuestBootstrap, GuestBrokerCertificates
from kestrel_sovereign.visual_computer.aws_ssm import AwsSsmForward, AwsSsmTlsLane, AwsSsmWorkerEnrollment
from kestrel_sovereign.visual_computer.local_worker import _tls_material
from kestrel_sovereign.visual_computer.worker_broker import LaneRole
from kestrel_sovereign.visual_computer.worker_profile import BROKER_PORTS, LocalWorkerProfile
from tests.unit.visual_computer.test_aws_ssm import (
    online,
    original_request as original_request,
    original_worker as original_worker,
    start_response,
)


@asynccontextmanager
async def current_admission():
    yield lambda: None


@pytest.mark.asyncio
async def test_original_guest_worker_boots_and_retires_through_pinned_lanes(
    tmp_path, original_request, original_worker,
):
    browser = os.environ.get("KESTREL_WORKSPACE_TEST_BROWSER_IMAGE")
    broker = os.environ.get("KESTREL_WORKSPACE_TEST_BROKER_IMAGE")
    docker = os.environ.get("KESTREL_WORKSPACE_TEST_DOCKER_SOCKET")
    if not (browser and broker and docker):
        pytest.skip("requires explicit owned ARM64 worker images and a local Docker daemon")
    with ExitStack() as stack:
        for port in BROKER_PORTS:
            listener = stack.enter_context(socket.socket())
            listener.bind(("127.0.0.1", port))

    request = original_request.model_copy(update={"image": browser})
    worker = replace(original_worker, client_token=request.digest())
    lease = EnvironmentLease(lease_id="aws-guest", request_id=request.request_id, quote_id="issued-quote",
        scope=request.scope, provider_id=PROVIDER, location="remote", state="pending",
        expires_at=worker.deadline, provider_resource_id=worker.instance_id)
    session = SessionRequest(session_id="aws-guest-browser", scope=lease.scope, lease_id=lease.lease_id,
        surface="browser", expires_at=lease.expires_at, required_capabilities=request.required_capabilities)
    profile = LocalWorkerProfile(browser, broker, fixed_loopback_ports=True)
    claim_file = tmp_path / "guest-bootstrap-claimed"
    guest = AwsGuestBootstrap(docker_socket=docker, profile=profile, claim_file=claim_file)
    credential = SecretStr(secrets.token_hex(32))
    ca, client_pin, roles, contexts = _tls_material(session.expires_at)
    certificates = GuestBrokerCertificates(ca, client_pin, roles)
    arguments = dict(credential=credential, certificates=certificates, current=lambda: None)

    async with guest.run(worker, request, lease, session, **arguments) as native:
        assert claim_file.is_file()
        assert native._broker_endpoints == BROKER_PORTS
        original_ids = tuple(native.containers.values())
        forwards = tuple(AwsSsmTlsLane(
            AwsSsmForward(worker, role.value, role.port).accept_start(start_response(role.value)).identity,
            roles[role.value]["sha256"], contexts[role.value],
        ) for role in LaneRole)
        enrollment = AwsSsmWorkerEnrollment(worker, forwards, request=request, lease=lease,
            management_node=online(worker), clock=lambda: datetime.now(UTC))
        ready = await enrollment.verify_browser(session, credential=credential, admission=current_admission)
        assert (ready.session_id, ready.lease_id, ready.state) == (session.session_id, lease.lease_id, "ready")
        enrollment.begin_retirement()
    for resource in original_ids:
        with pytest.raises(ResourceNotFound):
            await native.boundary.inspect(resource)
    for kind, target in (("network", native.network), ("volume", native.volume)):
        with pytest.raises(ResourceNotFound):
            await native.boundary.invoke([kind, "inspect", target])
    another_process = AwsGuestBootstrap(docker_socket=docker, profile=profile, claim_file=claim_file)
    with pytest.raises(ResourceConflict, match="already claimed"):
        async with another_process.run(worker, request, lease, session, **arguments):
            pytest.fail("one-shot guest bootstrap ran twice")
