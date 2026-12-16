"""Opt-in local ARM64 test through the real original browser and broker."""

from datetime import UTC, datetime, timedelta
import os
import secrets
from uuid import uuid4

from kestrel_sdk.artifacts import ArtifactRef
from kestrel_sdk.computer_use import ActionRequest, Click, ControlRequest, TypeText
from kestrel_sdk.resources import ResourceNotFound
from kestrel_sdk.workspaces import TransferLimits, WorkspaceExportRequest, WorkspaceImportRequest
import pytest

from kestrel_sovereign.visual_computer.local_worker import LocalTwoDomainDriver, LocalTwoDomainProvider
from kestrel_sovereign.visual_computer.runtime import VisualAction, VisualComputerRuntime
from kestrel_sovereign.visual_computer.worker_profile import DRIVER, PROFILE, PROVIDER


@pytest.mark.asyncio
async def test_browser_workspace_roundtrip_and_release(harness):
    browser = os.environ.get("KESTREL_WORKSPACE_TEST_BROWSER_IMAGE")
    broker = os.environ.get("KESTREL_WORKSPACE_TEST_BROKER_IMAGE")
    socket = os.environ.get("KESTREL_WORKSPACE_TEST_DOCKER_SOCKET")
    if not (browser and broker and socket):
        pytest.skip("requires an explicit fresh local browser/broker image pair and Docker socket")

    provider = LocalTwoDomainProvider(docker_socket=socket, browser_image=browser,
                                      broker_image=broker, credential_key=secrets.token_bytes(32))
    driver = LocalTwoDomainDriver(docker_socket=socket)
    runtime = VisualComputerRuntime(harness.repository, harness.runtime.authority,
                                    providers={PROVIDER: provider}, drivers={DRIVER: driver})
    context = harness.context(seconds=180)
    request = harness.request(context, request_id=uuid4().hex, provider_id=PROVIDER,
        profile_id=PROFILE, image=browser, ready_timeout_seconds=45,
        required_capabilities=frozenset({"screenshot", "click", "type", "files"}))
    with harness.bind(context):
        opened = await runtime.admit(context, request)
        resources = driver._connections[opened.session_id]
        original_containers = tuple(resources.containers.values())
        assert len(original_containers) == 2
        try:
            for action in (Click(x=20, y=20), TypeText(text="Two-domain staged invoice")):
                observation = await runtime.observe(context, opened.session_id)
                receipt = await runtime.act(context, ActionRequest(
                    action_id=uuid4().hex, session_id=opened.session_id,
                    observation_id=observation.frame.observation_id, control_epoch=opened.control_epoch,
                    not_after=datetime.now(UTC) + timedelta(seconds=15), action=action))
                assert receipt.outcome == "completed"
            paused = await runtime.control(context, opened.session_id, ControlRequest(
                request_id=uuid4().hex, session_id=opened.session_id,
                expected_control_epoch=opened.control_epoch, operation="pause"), action=VisualAction.STOP)
            assert paused.state == "paused" and paused.controller == "none"
            async with runtime.session_operation(context, opened.session_id) as (session, owner, check):
                transfer = owner.workspace_transfer()
                deadline = min(context.expires_at, session.expires_at)
                common = dict(session_id=session.session_id, lease_id=session.lease_id,
                    control_epoch=session.control_epoch, expires_at=deadline,
                    limits=TransferLimits(max_files=1, max_file_bytes=131072, max_total_bytes=131072))
                export = WorkspaceExportRequest(transfer_id=uuid4().hex, workspace_id="browser",
                    paths=("document.html",), entrypoint="document.html", **common)
                async with runtime.egress.activate_transfer(session, export.transfer_id, check, deadline=deadline):
                    snapshot = await transfer.prepare_export(session, export)
                    original = await transfer.read_export(session, snapshot.snapshot_id, "document.html")
                assert b"Two-domain staged invoice" in original.get_secret_value()
                pinned = ArtifactRef(artifact_id=uuid4().hex, revision_id=uuid4().hex)
                incoming = WorkspaceImportRequest(transfer_id=uuid4().hex, workspace_id="staged-invoice",
                                                   source=pinned, manifest=snapshot.manifest, **common)
                async with runtime.egress.activate_transfer(session, incoming.transfer_id, check, deadline=deadline):
                    await transfer.prepare_import(session, incoming)
                    file, = snapshot.manifest.files
                    await transfer.write_import_file(session, incoming.transfer_id, file, original)
                    materialized = await transfer.commit_import(session, incoming.transfer_id)
                assert materialized.source == pinned
                assert materialized.manifest_sha256 == snapshot.manifest.digest()
                released = await transfer.release_export(session, export.transfer_id)
                assert released.state == "released"
                reexport = export.model_copy(update={"transfer_id": uuid4().hex, "workspace_id": incoming.workspace_id})
                async with runtime.egress.activate_transfer(session, reexport.transfer_id, check, deadline=deadline):
                    returned = await transfer.prepare_export(session, reexport)
                    content = await transfer.read_export(session, returned.snapshot_id, "document.html")
                assert returned.manifest == snapshot.manifest
                assert content == original
                assert (await transfer.release_export(session, reexport.transfer_id)).state == "released"
        finally:
            assert (await runtime.release(context, opened.session_id))["released"] is True
        assert opened.session_id not in driver._connections
        for cid in original_containers:
            with pytest.raises(ResourceNotFound):
                await provider.boundary.inspect(cid)
