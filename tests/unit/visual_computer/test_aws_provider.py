"""Core registry, native SDK requests and exact encrypted EC2 lease ownership."""

import asyncio
import base64
from contextlib import AsyncExitStack, closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import os
import sys
from uuid import uuid4

import pytest
from kestrel_sdk.computer_use import ActionRequest, ControlRequest
from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown, ResourceUnsupported
from kestrel_sdk.workspaces import TransferLimits, WorkspaceExportRequest

from kestrel_sovereign.visual_computer.aws_driver import AwsSsmBrowserDriver
from kestrel_sovereign.visual_computer.aws_ec2_fleet import AwsEc2Fleet, EC2_ENDPOINT
from kestrel_sovereign.visual_computer.aws_ec2_launch import ENROLLMENT_PORT, PROVIDER, REGION, RETIREMENT_RESERVE
from kestrel_sovereign.visual_computer.aws_guest_entry import GuestConfiguration
from kestrel_sovereign.visual_computer.aws_provider import AWS_DRIVER, STS_ENDPOINT, AwsEc2EnvironmentProvider
from kestrel_sovereign.visual_computer.aws_ssm import SSM_DOCUMENT, SSM_ENDPOINT
from kestrel_sovereign.visual_computer.runtime import VisualAction, VisualComputerRuntime, VisualPolicy
from tests.unit.visual_computer.conftest import harness as harness
from tests.unit.visual_computer.test_aws_ec2_launch import (
    FLEET,
    TEMPLATE,
    description,
    native_instance as native_instance,
    original_template,
    pilot as pilot,
)
from tests.unit.visual_computer.test_aws_ssm import history, online, start_response
from tests.unit.visual_computer.test_aws_ssm_custody import local_forwarding_process


@pytest.mark.asyncio
@pytest.mark.parametrize("fleet_outcome", (
    "release", "expired", "lost_create", "no_worker", "preflight_declined", "wrong_account",
    "template_declined", "fleet_declined", "ssm_unknown", "deadline_while_enrolling",
    "retry_fleet_delete", "retry_template_delete", "confirm_template_absent",
))
async def test_registry_runtime_uses_one_durable_lease_for_ec2_and_ssm(
    harness, tmp_path, pilot, native_instance, fleet_outcome, monkeypatch,
):
    get_session = pytest.importorskip("botocore.session").get_session
    Config = pytest.importorskip("botocore.config").Config
    stub = pytest.importorskip("botocore.stub")
    pytest.importorskip("kestrel_cloud_runpod.remote_worker_tls")
    browser = os.getenv("KESTREL_WORKSPACE_TEST_BROWSER_IMAGE")
    broker = os.getenv("KESTREL_WORKSPACE_TEST_BROKER_IMAGE")
    socket = os.getenv("KESTREL_WORKSPACE_TEST_DOCKER_SOCKET")
    live_browser = fleet_outcome in {"release", "expired"}
    if live_browser and not all((browser, broker, socket)):
        pytest.skip("requires the pinned ARM64 browser and broker on a local Docker daemon")
    now = datetime.now(UTC)
    context = harness.context(seconds=300)
    assert context.tenant_id == "tenant"
    profile = pilot["profile"]
    if browser:
        profile = replace(profile, image_digest=browser.rpartition("@")[2])
    request = pilot["request"].model_copy(update={
        "scope": harness.runtime.scope(context), "requested_at": now, "expires_at": now+timedelta(minutes=3),
        "image": "kestrel-visual-browser@" + profile.image_digest, "ready_timeout_seconds": 45,
        "required_capabilities": frozenset({"screenshot", "click", "files"}), "idle_ttl_seconds": 60,
    })
    rates = replace(pilot["rates"], valid_until=request.expires_at + RETIREMENT_RESERVE)
    ami = {**pilot["described_ami"], "BlockDeviceMappings": [{"DeviceName": profile.root_device,
        "Ebs": {"SnapshotId": profile.root_snapshot_id, "VolumeSize": 25}}]}
    config = Config(retries={"total_max_attempts": 1}, proxies={})
    sdk = get_session()
    plugin, _ = local_forwarding_process(tmp_path)
    ec2 = sdk.create_client("ec2", region_name=REGION, endpoint_url=EC2_ENDPOINT, config=config,
                            aws_access_key_id="offline", aws_secret_access_key="offline")
    ssm = sdk.create_client("ssm", region_name=REGION, endpoint_url=SSM_ENDPOINT, config=config,
                            aws_access_key_id="offline", aws_secret_access_key="offline")
    sts = sdk.create_client("sts", region_name=REGION, endpoint_url=STS_ENDPOINT, config=config,
                            aws_access_key_id="offline", aws_secret_access_key="offline")
    provider = AwsEc2EnvironmentProvider(profile=profile, rates=rates, signing_key=b"x"*32,
                                         plugin=plugin, clients=(ec2, ssm, sts))
    driver = AwsSsmBrowserDriver()
    runtime = VisualComputerRuntime(harness.repository, harness.runtime.authority,
        providers={PROVIDER: provider}, drivers={AWS_DRIVER: driver},
        policy=VisualPolicy(permitted_locations=frozenset({"remote"}), operation_seconds=100,
            max_hourly_cost_usd=Decimal("0.20"), max_total_cost_usd=Decimal("2.00")),
        check_destination=lambda _: None)

    # The fixture profiles use their original immutable identities. The
    # customer request and short wall-clock expiry are generated by this test.
    launch, instance = native_instance
    plan = replace(launch, client_token=request.digest(), profile=profile,
        fleet_deadline=request.expires_at.replace(microsecond=0),
        enrollment_public_key=provider._signer(request).public_key().public_bytes_raw())
    version = original_template(plan)
    fleet = description(plan) | {"ClientToken": request.digest()}
    instance = {**instance, "Tags": plan.launch_template_parameters()["LaunchTemplateData"]["TagSpecifications"][0]["Tags"]}
    worker_args = {"FleetId": FLEET,
        "ActiveInstances": [{"InstanceId": instance["InstanceId"], "InstanceType": instance["InstanceType"]}]}
    reservation = {"OwnerId": "123456789012", "Instances": [instance]}
    worker = plan.bind_running_worker(fleet=fleet, original_template=version, membership=worker_args,
                                        reservation=reservation, now=now)
    lookup = worker.retirement_lookup_parameters()
    retired = {"Reservations": [{"OwnerId": worker.account_id,
        "Instances": [{**instance, "State": {"Name": "terminated"}}]}]}
    loop = asyncio.get_running_loop()
    native_writes = []
    activity_before_worker_start = None

    def read():
        return asyncio.run_coroutine_threadsafe(harness.repository.get(
            request.scope, request_id=request.request_id), loop).result(4)

    def watch(client, name, stage, *, releasing=False):
        operation = getattr(client, name)

        def native(**params):
            nonlocal activity_before_worker_start
            saved = read()
            assert saved.aws_ec2.stage == stage and saved.lease.lease_id == saved.aws_ec2.lease_id == saved.session_id
            assert saved.aws_ec2.account_id == "123456789012"
            assert saved.phase == ("releasing" if releasing else "acquiring")
            if name == "create_launch_template":
                activity_before_worker_start = saved.last_activity_at
            native_writes.append((name, saved.lease.lease_id))
            return operation(**params)

        monkeypatch.setattr(client, name, native)

    watch(ec2, "create_launch_template", "template_pending")
    watch(ec2, "create_fleet", "fleet_pending")
    watch(ec2, "delete_fleets", "fleet_closing", releasing=True)
    watch(ec2, "delete_launch_template", "template_closing", releasing=True)
    clients = AsyncExitStack()
    async with clients:
        clients.enter_context(closing(ec2))
        clients.enter_context(closing(ssm))
        clients.enter_context(closing(sts))
        e = clients.enter_context(stub.Stubber(ec2))
        s = clients.enter_context(stub.Stubber(ssm))
        identity = clients.enter_context(stub.Stubber(sts))

        def checked_account(account="123456789012"):
            identity.add_response("get_caller_identity", {
                "UserId": "offline", "Account": account, "Arn": f"arn:aws:iam::{account}:user/offline",
            }, {})

        if fleet_outcome == "wrong_account":
            checked_account("999999999999")
            with harness.bind(context):
                with pytest.raises(ResourceConflict, match="original EC2 lease account"):
                    await runtime.admit(context, request)
            row = await harness.repository.get(request.scope, request_id=request.request_id)
            assert row.phase == "retired" and row.aws_ec2 is None and not native_writes
            identity.assert_no_pending_responses()
            return
        checked_account()
        if fleet_outcome == "preflight_declined":
            e.add_response("describe_images", {"Images": [{**ami, "State": "pending"}]}, {"ImageIds": [profile.ami_id]})
            e.add_response("describe_subnets", {"Subnets": [pilot["described_subnet"]]}, {"SubnetIds": [profile.subnet_id]})
            e.add_response("describe_security_groups", {"SecurityGroups": [pilot["described_security_group"]]},
                           {"GroupIds": [profile.security_group_id]})
            with harness.bind(context):
                with pytest.raises(ResourceUnsupported, match="AMI"):
                    await runtime.admit(context, request)
            row = await harness.repository.get(request.scope, request_id=request.request_id)
            assert row.phase == "retired" and row.aws_ec2 is None and row.lease is None and not native_writes
            e.assert_no_pending_responses()
            identity.assert_no_pending_responses()
            return

        def template_removed():
            e.add_response("delete_launch_template", {"LaunchTemplate": {"LaunchTemplateId": TEMPLATE}},
                           {"LaunchTemplateId": TEMPLATE})
            e.add_response("describe_launch_templates", {"LaunchTemplates": []}, {"LaunchTemplateIds": [TEMPLATE]})

        def fleet_removed():
            e.add_response("describe_fleets", {"Fleets": [fleet]}, {"FleetIds": [FLEET]})
            e.add_response("delete_fleets", {"SuccessfulFleetDeletions": [{"FleetId": FLEET}]},
                           {"FleetIds": [FLEET], "TerminateInstances": True})
            e.add_response("describe_fleets", {"Fleets": [{**fleet, "FleetState": "deleted"}]}, {"FleetIds": [FLEET]})

        tags = [{"Name": "tag:KestrelVisualPilot", "Values": [request.digest()]}]
        e.add_response("describe_images", {"Images": [ami]}, {"ImageIds": [profile.ami_id]})
        e.add_response("describe_subnets", {"Subnets": [pilot["described_subnet"]]}, {"SubnetIds": [profile.subnet_id]})
        e.add_response("describe_security_groups", {"SecurityGroups": [pilot["described_security_group"]]},
                       {"GroupIds": [profile.security_group_id]})
        if fleet_outcome == "template_declined":
            e.add_client_error("create_launch_template", service_error_code="InvalidParameterValue", http_status_code=400,
                               expected_params=plan.launch_template_parameters())
            with harness.bind(context):
                with pytest.raises(ResourceUnsupported, match="was declined"):
                    await runtime.admit(context, request)
                row = await harness.repository.get(request.scope, request_id=request.request_id)
                assert row.aws_ec2.stage == "template_declined" and row.lease.provider_resource_id is None
                checked_account()
                assert (await runtime.release(context, row.session_id))["released"]
            assert native_writes == [("create_launch_template", row.lease.lease_id)]
            e.assert_no_pending_responses()
            identity.assert_no_pending_responses()
            return
        e.add_response("create_launch_template", {"LaunchTemplate": {
            "LaunchTemplateId": TEMPLATE, "LaunchTemplateName": version["LaunchTemplateName"],
            "LatestVersionNumber": 1, "DefaultVersionNumber": 1}}, plan.launch_template_parameters())
        e.add_response("describe_launch_template_versions", {"LaunchTemplateVersions": [version]},
                       {"LaunchTemplateId": TEMPLATE, "Versions": ["1"]})
        template_retry = fleet_outcome in {"retry_template_delete", "confirm_template_absent"}
        fleet_declined = fleet_outcome == "fleet_declined" or template_retry
        if fleet_outcome in {"lost_create", "no_worker", "retry_fleet_delete"} or fleet_declined:
            if fleet_outcome == "lost_create":
                e.add_client_error("create_fleet", service_error_code="InternalError", http_status_code=500,
                                   expected_params=plan.fleet_parameters(version))
            elif fleet_declined:
                e.add_client_error("create_fleet", service_error_code="UnauthorizedOperation", http_status_code=403,
                                   expected_params=plan.fleet_parameters(version))
            else:
                e.add_response("create_fleet", {"FleetId": FLEET}, plan.fleet_parameters(version))
                e.add_response("describe_fleets", {"Fleets": [fleet]}, {"FleetIds": [FLEET]})
                e.add_client_error("describe_fleet_instances", service_error_code="InternalError", http_status_code=500,
                                   expected_params={"FleetId": FLEET})
            error = ResourceUnsupported if fleet_declined else ResourceOutcomeUnknown
            with harness.bind(context):
                with pytest.raises(error):
                    await runtime.admit(context, request)
                row = await harness.repository.get(request.scope, request_id=request.request_id)
                expected_stage = "fleet_declined" if fleet_declined else (
                    "fleet_pending" if fleet_outcome == "lost_create" else "fleet_ready")
                assert row.aws_ec2.stage == expected_stage and row.lease.provider_resource_id is None
                if fleet_outcome == "no_worker":
                    old_activity = runtime._now() - timedelta(seconds=request.idle_ttl_seconds + 1)
                    await runtime.repository.save(request.scope, row.model_copy(update={"last_activity_at": old_activity}))
                    assert await runtime.maintain_owned_sessions(request.scope) == []
                if fleet_outcome == "lost_create":
                    with pytest.raises(ResourceOutcomeUnknown, match="no create replay"):
                        await runtime.reconcile_request(context, request.request_id)
                    e.add_response("describe_fleets", {"Fleets": []}, {"MaxResults": 100})
                    checked_account()
                    with pytest.raises(ResourceOutcomeUnknown, match="acknowledgement needs reconciliation"):
                        await runtime.release(context, row.session_id)
                    e.add_response("describe_fleets", {"Fleets": [fleet]}, {"MaxResults": 100})
                if fleet_outcome == "retry_fleet_delete":
                    e.add_response("describe_fleets", {"Fleets": [fleet]}, {"FleetIds": [FLEET]})
                    e.add_client_error("delete_fleets", service_error_code="InternalError", http_status_code=500,
                                       expected_params={"FleetIds": [FLEET], "TerminateInstances": True})
                    checked_account()
                    with pytest.raises(ResourceOutcomeUnknown, match="delete_fleets outcome is unconfirmed"):
                        await runtime.release(context, row.session_id)
                    held = await harness.repository.get(request.scope, session_id=row.session_id)
                    assert held.phase == "releasing" and held.aws_ec2.stage == "fleet_closing"
                if not fleet_declined:
                    fleet_removed()
                    network = [{"Name": "subnet-id", "Values": [profile.subnet_id]},
                               {"Name": "group-id", "Values": [profile.security_group_id]}]
                    retained = [{"NetworkInterfaceId": worker.interface_id}]
                    replies = (retained, []) if fleet_outcome == "no_worker" else ([],)
                    for interfaces in replies:
                        e.add_response("describe_launch_template_versions", {"LaunchTemplateVersions": [version]},
                                       {"LaunchTemplateId": TEMPLATE, "Versions": ["1"]})
                        e.add_response("describe_volumes", {"Volumes": []}, {"Filters": tags})
                        e.add_response("describe_network_interfaces", {"NetworkInterfaces": interfaces},
                                       {"Filters": network, "MaxResults": 5})
                if template_retry:
                    e.add_client_error("delete_launch_template", service_error_code="InternalError", http_status_code=500,
                                       expected_params={"LaunchTemplateId": TEMPLATE})
                    checked_account()
                    with pytest.raises(ResourceOutcomeUnknown, match="delete_launch_template outcome is unconfirmed"):
                        await runtime.release(context, row.session_id)
                    held = await harness.repository.get(request.scope, session_id=row.session_id)
                    assert held.phase == "releasing" and held.aws_ec2.stage == "template_closing"
                    templates = [] if fleet_outcome == "confirm_template_absent" else [{
                        "LaunchTemplateId": TEMPLATE, "LaunchTemplateName": version["LaunchTemplateName"],
                    }]
                    e.add_response("describe_launch_templates", {"LaunchTemplates": templates},
                                   {"LaunchTemplateIds": [TEMPLATE]})
                if fleet_outcome != "confirm_template_absent":
                    template_removed()
                checked_account()
                if fleet_outcome == "no_worker":
                    with pytest.raises(ResourceOutcomeUnknown, match="attachment retirement"):
                        await runtime.release(context, row.session_id)
                    held = await harness.repository.get(request.scope, session_id=row.session_id)
                    assert held.aws_ec2.stage == "fleet_terminated"
                    checked_account()
                assert (await runtime.release(context, row.session_id))["released"]
            e.assert_no_pending_responses()
            identity.assert_no_pending_responses()
            assert [name for name, _ in native_writes].count("create_fleet") == 1
            if fleet_outcome == "retry_fleet_delete":
                assert [name for name, _ in native_writes].count("delete_fleets") == 2
            if template_retry:
                assert [name for name, _ in native_writes].count("delete_launch_template") == (
                    1 if fleet_outcome == "confirm_template_absent" else 2)
            assert all(lease_id == row.lease.lease_id for _, lease_id in native_writes)
            return

        e.add_response("create_fleet", {"FleetId": FLEET}, plan.fleet_parameters(version))
        e.add_response("describe_fleets", {"Fleets": [fleet]}, {"FleetIds": [FLEET]})
        e.add_response("describe_fleet_instances", worker_args, {"FleetId": FLEET})
        e.add_response("describe_instances", {"Reservations": [reservation]}, {"InstanceIds": [worker.instance_id]})
        checked_account()
        progress = {"VolumeId": worker.volume_id, "AvailabilityZone": profile.zone,
                    "InitializationStatusDetails": {"InitializationType": "provisioned-rate"},
                    "VolumeStatus": {"Details": [{"Name": "initialization-state", "Status": "initializing"}]}}
        e.add_response("describe_volume_status", {"VolumeStatuses": [progress]}, {"VolumeIds": [worker.volume_id]})
        completed = {**progress, "VolumeStatus": {"Details": [{"Name": "initialization-state", "Status": "completed"}]}}
        e.add_response("describe_volume_status", {"VolumeStatuses": [completed]}, {"VolumeIds": [worker.volume_id]})
        if fleet_outcome == "deadline_while_enrolling":
            s.add_client_error("describe_instance_information", service_error_code="InternalServerError",
                               http_status_code=500, expected_params=worker.management_node_parameters())
            deleting = {"Fleets": [{**fleet, "FleetState": "deleted_terminating"}]}
            fleet_lookup = {"FleetIds": [FLEET]}
            e.add_response("describe_fleets", deleting, fleet_lookup)
            e.add_client_error("describe_instances", service_error_code="InvalidInstanceID.NotFound",
                               expected_params=lookup["DescribeInstances"])
            for instance, volumes, interfaces in (
                ({"Reservations": [reservation]}, [], []),
                (retired, [{"VolumeId": worker.volume_id}], []),
                (retired, [], [{"NetworkInterfaceId": worker.interface_id}]),
                (retired, [], []),
            ):
                e.add_response("describe_fleets", deleting, fleet_lookup)
                e.add_response("describe_instances", instance, lookup["DescribeInstances"])
                e.add_response("describe_volumes", {"Volumes": volumes}, lookup["DescribeVolumes"])
                # AWS can return empty pages even for a filter on one ENI ID.
                e.add_response("describe_network_interfaces", {"NetworkInterfaces": [], "NextToken": "next-eni-page"},
                               lookup["DescribeNetworkInterfaces"])
                e.add_response("describe_network_interfaces", {"NetworkInterfaces": interfaces},
                               {**lookup["DescribeNetworkInterfaces"], "NextToken": "next-eni-page"})
            template_removed()
            with harness.bind(context):
                with pytest.raises(ResourceOutcomeUnknown, match="management status"):
                    await runtime.admit(context, request)
                row = await harness.repository.get(request.scope, request_id=request.request_id)
                assert row.aws_ec2.stage == "worker_ready" and row.aws_ssm is None
                expires_at = row.lease.expires_at
                monkeypatch.setattr(runtime, "_now", lambda: expires_at + timedelta(seconds=1))
                for _ in range(4):
                    checked_account()
                    assert await runtime.maintain_owned_sessions(request.scope) == [row.session_id]
                    held = await harness.repository.get(request.scope, session_id=row.session_id)
                    assert held.phase == "releasing" and held.aws_ec2.stage == "fleet_closing"
                checked_account()
                assert await runtime.maintain_owned_sessions(request.scope) == []
            e.assert_no_pending_responses()
            s.assert_no_pending_responses()
            identity.assert_no_pending_responses()
            settled = await harness.repository.get(request.scope, session_id=row.session_id)
            assert settled.phase == "released" and settled.aws_ec2.stage == "retired"
            assert settled.lease.lease_id == row.lease.lease_id and settled.lease.state == "released"
            assert native_writes == [(name, row.lease.lease_id) for name in (
                "create_launch_template", "create_fleet", "delete_launch_template",
            )]
            return
        s.add_response("describe_instance_information", online(worker), worker.management_node_parameters())
        if fleet_outcome == "ssm_unknown":
            s.add_client_error("start_session", service_error_code="InternalServerError", http_status_code=500,
                               expected_params={"Target": worker.instance_id, "DocumentName": SSM_DOCUMENT,
                                                "Parameters": stub.ANY})
            fleet_removed()
            e.add_client_error("describe_instances", service_error_code="InvalidInstanceID.NotFound",
                               expected_params=lookup["DescribeInstances"])
            e.add_response("describe_volumes", {"Volumes": []}, lookup["DescribeVolumes"])
            e.add_response("describe_network_interfaces", {"NetworkInterfaces": []}, lookup["DescribeNetworkInterfaces"])
            template_removed()
            session_lookup = {"State": "Active", "Filters": [{"key": "Target", "value": worker.instance_id}]}
            s.add_response("describe_sessions", {"Sessions": [], "NextToken": "unknown"}, session_lookup)
            s.add_response("describe_sessions", {"Sessions": []}, session_lookup)
            with harness.bind(context):
                with pytest.raises(ResourceOutcomeUnknown, match="start"):
                    await runtime.admit(context, request)
                row = await harness.repository.get(request.scope, request_id=request.request_id)
                assert row.aws_ssm.bootstrap.state == "starting"
                checked_account()
                with pytest.raises(ResourceOutcomeUnknown, match="active SSM sessions"):
                    await runtime.release(context, row.session_id)
                checked_account()
                assert await runtime.maintain_owned_sessions(request.scope) == []
            e.assert_no_pending_responses()
            s.assert_no_pending_responses()
            identity.assert_no_pending_responses()
            row = await harness.repository.get(request.scope, request_id=request.request_id)
            assert row.phase == "released" and row.aws_ec2.stage == "retired" and row.aws_ssm.retired
            return
        if fleet_outcome != "expired":
            e.add_response("describe_fleets", {"Fleets": [fleet]}, {"FleetIds": [FLEET]})
            e.add_response("delete_fleets", {"SuccessfulFleetDeletions": [{"FleetId": FLEET}]},
                           {"FleetIds": [FLEET], "TerminateInstances": True})
        e.add_response("describe_fleets", {"Fleets": [{**fleet, "FleetState": "deleted"}]}, {"FleetIds": [FLEET]})
        if fleet_outcome == "expired":
            e.add_client_error("describe_instances", service_error_code="InvalidInstanceID.NotFound",
                               expected_params=lookup["DescribeInstances"])
        else:
            e.add_response("describe_instances", retired, lookup["DescribeInstances"])
        e.add_response("describe_volumes", {"Volumes": [{"VolumeId": worker.volume_id}]}, lookup["DescribeVolumes"])
        e.add_response("describe_network_interfaces", {"NetworkInterfaces": []}, lookup["DescribeNetworkInterfaces"])
        if fleet_outcome == "expired":
            e.add_client_error("describe_instances", service_error_code="InvalidInstanceID.NotFound",
                               expected_params=lookup["DescribeInstances"])
        else:
            e.add_response("describe_instances", retired, lookup["DescribeInstances"])
        e.add_response("describe_volumes", {"Volumes": []}, lookup["DescribeVolumes"])
        e.add_response("describe_network_interfaces", {"NetworkInterfaces": []}, lookup["DescribeNetworkInterfaces"])
        template_removed()
        for role in ("bootstrap", "normal", "priority"):
            s.add_response("start_session", start_response(role), {
                "Target": worker.instance_id, "DocumentName": SSM_DOCUMENT, "Parameters": stub.ANY})
        for role in ("normal", "priority", "bootstrap"):
            sid = "pilot-" + role
            s.add_response("terminate_session", {"SessionId": sid}, {"SessionId": sid})
            status = "Terminating" if fleet_outcome == "expired" and role == "bootstrap" else "Terminated"
            s.add_response("describe_sessions", history(worker, role, status), {
                "State": "History", "Filters": [{"key": "SessionId", "value": sid}]})
        if fleet_outcome == "expired":
            bootstrap_lookup = {"State": "History", "Filters": [{"key": "SessionId", "value": "pilot-bootstrap"}]}
            active_lookup = {"State": "Active", "Filters": [{"key": "Target", "value": worker.instance_id}]}
            pending = history(worker, "bootstrap", "Terminating")
            s.add_response("describe_sessions", pending, bootstrap_lookup)
            s.add_response("describe_sessions", history(worker, "bootstrap", "Connected"), active_lookup)
            s.add_response("describe_sessions", pending, bootstrap_lookup)
            s.add_response("describe_sessions", {"Sessions": []}, active_lookup)
            s.add_response("describe_sessions", pending, bootstrap_lookup)

        key = base64.b64encode(plan.enrollment_public_key).decode()
        settings = GuestConfiguration(docker_socket=socket, claim_file=str(tmp_path/"guest-claim"),
            approved_browser_image=request.image, browser_image=browser, broker_image=broker, signer_public_key=key)
        guest_config = tmp_path/"guest-config.json"
        guest_config.write_text(settings.model_dump_json())
        guest_outcome = loop.create_future()

        async def guest(reader, writer):
            process = await asyncio.create_subprocess_exec(sys.executable, "-B", "-m",
                "kestrel_sovereign.visual_computer.aws_guest_entry", str(guest_config),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)

            async def input_stream():
                while chunk := await reader.read(65536):
                    process.stdin.write(chunk)
                    await process.stdin.drain()
                process.stdin.close()

            task = asyncio.create_task(input_stream())
            try:
                while chunk := await process.stdout.read(65536):
                    writer.write(chunk)
                    await writer.drain()
                guest_outcome.set_result(await process.wait())
            finally:
                writer.close()
                await writer.wait_closed()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                if process.returncode is None:
                    process.kill()
                    await process.wait()

        await clients.enter_async_context(await asyncio.start_server(guest, "127.0.0.1", ENROLLMENT_PORT))
        with harness.bind(context):
            session = await runtime.admit(context, request)
            assert session.driver_id == AWS_DRIVER
            row = await harness.repository.get(request.scope, session_id=session.session_id)
            assert activity_before_worker_start >= request.requested_at
            assert row.last_activity_at > activity_before_worker_start
            assert row.aws_ec2.worker == worker == row.aws_ssm.worker
            assert row.lease.lease_id == row.aws_ec2.lease_id == row.aws_ssm.lease_id == session.lease_id
            # Reproduce an EC2 guest clock ahead of the Core host on the
            # same authenticated transport used by real browser input.
            original_rpc = driver._session_rpc
            guest_time = None

            async def observe_with_fast_guest(session, name, **arguments):
                nonlocal guest_time
                result = await original_rpc(session, name, **arguments)
                if name == "observe":
                    captured = datetime.fromisoformat(result["frame"]["observed_at"])
                    guest_time = captured + timedelta(seconds=5)
                    result["frame"]["observed_at"] = guest_time.isoformat()
                return result

            with monkeypatch.context() as skew:
                if fleet_outcome == "release":
                    skew.setattr(driver, "_session_rpc", observe_with_fast_guest)
                requested_at = runtime._now()
                observation = await runtime.observe(context, session.session_id)
                if fleet_outcome == "release":
                    assert requested_at <= observation.frame.observed_at < guest_time
                    assert observation.frame.observed_at <= runtime._now()
            assert observation.image.get_secret_value().startswith(b"\x89PNG")
            action = ActionRequest(action_id="offline-click", session_id=session.session_id,
                observation_id=observation.frame.observation_id, control_epoch=session.control_epoch,
                not_after=datetime.now(UTC)+timedelta(seconds=20), action={"kind": "click", "x": 10, "y": 10})
            assert (await runtime.act(context, action)).outcome == "completed"
            if fleet_outcome == "release":
                paused = await runtime.control(context, session.session_id, ControlRequest(
                    request_id=uuid4().hex, session_id=session.session_id, expected_control_epoch=session.control_epoch,
                    operation="pause"), action=VisualAction.STOP)
                assert paused.state == "paused" and paused.controller == "none"
                async with runtime.session_operation(context, session.session_id) as (paused, adapter, current):
                    assert paused.lease_id == row.lease.lease_id
                    transfer = adapter.workspace_transfer()
                    deadline = min(context.expires_at, paused.expires_at)
                    export = WorkspaceExportRequest(transfer_id=uuid4().hex, workspace_id="browser",
                        session_id=paused.session_id, lease_id=paused.lease_id, control_epoch=paused.control_epoch,
                        expires_at=deadline, paths=("document.html",), entrypoint="document.html",
                        limits=TransferLimits(max_files=1, max_file_bytes=131072, max_total_bytes=131072))
                    async with runtime.egress.activate_transfer(paused, export.transfer_id, current, deadline=deadline):
                        snapshot = await transfer.prepare_export(paused, export)
                        received = await transfer.read_export(paused, snapshot.snapshot_id, "document.html")
                    assert b"<html" in received.get_secret_value()
                    assert (await transfer.release_export(paused, export.transfer_id)).state == "released"
            checked_account()
            with pytest.raises(ResourceOutcomeUnknown):
                await runtime.release(context, session.session_id)
            held = await harness.repository.get(request.scope, session_id=session.session_id)
            assert held.phase == "releasing" and held.aws_ec2.stage == "fleet_terminated"
            if fleet_outcome == "expired":
                assert held.aws_ssm.bootstrap.state == "closing"
                checked_account("999999999999")
                assert await runtime.maintain_owned_sessions(request.scope) == [session.session_id]
                checked_account()
                assert await runtime.maintain_owned_sessions(request.scope) == [session.session_id]
                held = await harness.repository.get(request.scope, session_id=session.session_id)
                assert held.aws_ec2.stage == "retired" and held.aws_ssm.bootstrap.state == "closing"
                checked_account()
                assert await runtime.maintain_owned_sessions(request.scope) == [session.session_id]
                held = await harness.repository.get(request.scope, session_id=session.session_id)
                assert held.aws_ssm.retired
                checked_account()
                assert await runtime.maintain_owned_sessions(request.scope) == []
            else:
                checked_account()
                assert await runtime.release(context, session.session_id) == {"session_id": session.session_id, "released": True}
            assert await asyncio.wait_for(guest_outcome, 5) == 0
        e.assert_no_pending_responses()
        s.assert_no_pending_responses()
        identity.assert_no_pending_responses()
        row = await harness.repository.get(request.scope, session_id=session.session_id)
        assert row.phase == "released" and row.aws_ec2.stage == "retired" and row.aws_ssm.retired
        assert all(lease_id == session.lease_id for _, lease_id in native_writes)
        expected_writes = ["create_launch_template", "create_fleet"]
        if fleet_outcome == "release":
            expected_writes.append("delete_fleets")
        assert [name for name, _ in native_writes] == expected_writes + ["delete_launch_template"]
        assert not provider._connections and not provider.ssm._plugins


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["foreign_volume", "unprovisioned", "missing_telemetry"])
async def test_root_initialization_requires_original_provisioned_volume(native_instance, fault):
    get_session = pytest.importorskip("botocore.session").get_session
    Config = pytest.importorskip("botocore.config").Config
    Stubber = pytest.importorskip("botocore.stub").Stubber
    launch, instance = native_instance
    worker = launch.bind_running_worker(
        fleet=description(launch), original_template=original_template(launch),
        membership={"FleetId": FLEET, "ActiveInstances": [{
            "InstanceId": instance["InstanceId"], "InstanceType": instance["InstanceType"],
        }]},
        reservation={"OwnerId": launch.profile.instance_profile_arn.split(":")[4], "Instances": [instance]},
        now=launch.fleet_deadline - timedelta(seconds=1),
    )
    client = get_session().create_client("ec2", region_name=REGION, endpoint_url=EC2_ENDPOINT,
        config=Config(retries={"total_max_attempts": 1}), aws_access_key_id="offline", aws_secret_access_key="offline")
    with closing(client), Stubber(client) as stub:
        outcome = {
            "AvailabilityZone": launch.profile.zone, "VolumeId": worker.volume_id,
            "InitializationStatusDetails": {"InitializationType": "provisioned-rate"},
            "VolumeStatus": {"Details": [{"Name": "initialization-state", "Status": "completed"}]},
        }
        failure, reason = ResourceConflict, "initialization"
        if fault == "foreign_volume":
            outcome["VolumeId"] = "vol-" + "0" * 17
        elif fault == "unprovisioned":
            outcome["InitializationStatusDetails"]["InitializationType"] = "default"
        else:
            outcome.pop("InitializationStatusDetails")
            failure, reason = ResourceOutcomeUnknown, "initialization is unconfirmed"
        stub.add_response("describe_volume_status", {"VolumeStatuses": [outcome]}, {"VolumeIds": [worker.volume_id]})
        fleet = AwsEc2Fleet(None, client)
        with pytest.raises(failure, match=reason):
            await fleet.wait_for_initialized_root(worker, current=lambda: None, zone=launch.profile.zone, timeout=.15)
        stub.assert_no_pending_responses()
