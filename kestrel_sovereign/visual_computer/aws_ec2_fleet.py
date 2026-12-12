"""Authorize exact EC2 Fleet calls from their durable visual lease."""

import asyncio
from datetime import UTC, datetime
import hashlib
import json
import re

from kestrel_sdk.computer_use import EnvironmentLease
from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown, ResourceUnsupported

from kestrel_sovereign._async_ownership import run_blocking_operation
from .aws_ec2_launch import PROVIDER, REGION
from .aws_ec2_state import AwsEc2FleetState, FLEET_ID, TEMPLATE_ID


EC2_ENDPOINT = f"https://ec2.{REGION}.amazonaws.com"
_INSTANCE_ID = re.compile(r"i-[a-f0-9]{17}")
_CREATE_CALLS = {"create_launch_template", "create_fleet"}
_CREATE_REFUSALS = {"UnauthorizedOperation", "InvalidParameterValue", "InvalidParameterCombination", "MissingParameter",
                    "UnsupportedOperation"}


def one(response, key):
    values = response.get(key, [])
    if response.get("NextToken") or len(values) != 1:
        raise ResourceOutcomeUnknown(f"original EC2 {key} receipt is unconfirmed")
    return values[0]


class AwsEc2CreateDeclined(ResourceUnsupported):
    """The original authorized AWS operation was explicitly refused without a create."""


def _template_digest(parameters):
    return hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()


class AwsEc2Fleet:
    def __init__(self, repository, client, *, clock=lambda: datetime.now(UTC)):
        if (client.meta.service_model.service_name != "ec2" or client.meta.region_name != REGION
                or client.meta.endpoint_url != EC2_ENDPOINT
                or (client.meta.config.retries or {}).get("total_max_attempts") != 1):
            raise ResourceConflict("original regional EC2 client with a single attempt required")
        self.repository, self.client, self.clock = repository, client, clock

    async def call(self, name, current, *, instance_already_terminated=False, **kwargs):
        from botocore.exceptions import BotoCoreError, ClientError, ParamValidationError
        current()
        try:
            result = await run_blocking_operation(lambda: getattr(self.client, name)(**kwargs))
        except ClientError as error:
            # Only the exact target-specific not-found code settles a previously
            # issued template deletion. It is checked at that transition.
            code = error.response.get("Error", {}).get("Code")
            http_status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
            if name in _CREATE_CALLS and code in _CREATE_REFUSALS and 400 <= http_status < 500:
                raise AwsEc2CreateDeclined(f"original EC2 {name} was declined") from None
            if name == "describe_launch_templates" and code == "InvalidLaunchTemplateId.NotFound":
                result = {"LaunchTemplates": []}
            elif (instance_already_terminated and name == "describe_instances"
                    and code == "InvalidInstanceID.NotFound"):
                result = {"Reservations": []}
            else:
                raise ResourceOutcomeUnknown(f"original EC2 {name} outcome is unconfirmed") from None
        except ParamValidationError:
            if name in _CREATE_CALLS:
                raise AwsEc2CreateDeclined(f"original EC2 {name} parameters were declined locally") from None
            raise ResourceOutcomeUnknown(f"original EC2 {name} parameters are invalid") from None
        except (BotoCoreError, OSError):
            raise ResourceOutcomeUnknown(f"original EC2 {name} outcome is unconfirmed") from None
        current()
        return result

    async def _advance(self, record, progress, current, **changes):
        await self.repository.advance_aws_ec2(record.request.scope, record, progress, guard=current, **changes)

    async def acquire(self, record, plan, *, current):
        request = record.request
        params = plan.launch_template_parameters()
        digest = _template_digest(params)
        state = record.aws_ec2
        if state is not None:
            state.require_record(record)
            if state.plan_sha256 != digest or state.stage not in {"template_ready", "fleet_ready"}:
                raise ResourceOutcomeUnknown("original EC2 acquisition may have dispatched; no create replay")
        if state is None:
            lease = EnvironmentLease(lease_id=record.session_id, request_id=request.request_id,
                quote_id=record.quote.quote_id, scope=request.scope, provider_id=PROVIDER, location="remote",
                state="pending", expires_at=plan.fleet_deadline)
            state = AwsEc2FleetState(lease_id=lease.lease_id, account_id=plan.profile.instance_profile_arn.split(":")[4],
                                     client_token=plan.client_token,
                                     deadline=plan.fleet_deadline, plan_sha256=digest)
            await self._advance(record, state, current, lease=lease, phase="acquiring")
            try:
                result = await self.call("create_launch_template", current, **params)
            except AwsEc2CreateDeclined:
                await self._advance(record, state.advance("template_declined"), current)
                raise
            template = result.get("LaunchTemplate", {})
            template_id = template.get("LaunchTemplateId", "")
            if (not TEMPLATE_ID.fullmatch(template_id) or template.get("LaunchTemplateName") != params["LaunchTemplateName"]
                    or template.get("LatestVersionNumber") != 1 or template.get("DefaultVersionNumber") != 1):
                raise ResourceOutcomeUnknown("original EC2 launch template acknowledgement differs")
            state = state.advance("template_ready", template_id=template_id)
            await self._advance(record, state, current)
        version = one(await self.call("describe_launch_template_versions", current,
            LaunchTemplateId=state.template_id, Versions=["1"]), "LaunchTemplateVersions")
        fleet_parameters = plan.fleet_parameters(version)
        if version["LaunchTemplateId"] != state.template_id:
            raise ResourceConflict("original EC2 launch template version differs")
        if state.stage == "template_ready":
            await self._advance(record, state.advance("fleet_pending"), current)
            try:
                result = await self.call("create_fleet", current, **fleet_parameters)
            except AwsEc2CreateDeclined:
                await self._advance(record, record.aws_ec2.advance("fleet_declined"), current)
                raise
            fleet_id = result.get("FleetId", "")
            if not FLEET_ID.fullmatch(fleet_id):
                raise ResourceOutcomeUnknown("original EC2 Fleet acknowledgement differs")
            state = record.aws_ec2.advance("fleet_ready", fleet_id=fleet_id)
            await self._advance(record, state, current)
        async with asyncio.timeout(request.ready_timeout_seconds):
            while True:
                fleet = one(await self.call("describe_fleets", current, FleetIds=[state.fleet_id]), "Fleets")
                if fleet.get("FleetId") != state.fleet_id:
                    raise ResourceConflict("original EC2 Fleet differs")
                if fleet.get("FleetState") == "active":
                    plan.validate_active_fleet(fleet, original_template=version, now=self.clock())
                    membership = await self.call("describe_fleet_instances", current, FleetId=state.fleet_id)
                    if membership.get("FleetId") != state.fleet_id or membership.get("NextToken"):
                        raise ResourceConflict("original EC2 Fleet membership differs")
                    members = membership.get("ActiveInstances", [])
                    if members:
                        member = one(membership, "ActiveInstances")
                        instance_id = member.get("InstanceId", "")
                        if not _INSTANCE_ID.fullmatch(instance_id):
                            raise ResourceConflict("original EC2 Fleet member differs")
                        reservation = one(await self.call("describe_instances", current,
                            InstanceIds=[instance_id]), "Reservations")
                        instance = one(reservation, "Instances")
                        if instance.get("State", {}).get("Name") == "running" and (
                                instance.get("MetadataOptions", {}).get("State") == "applied"):
                            break
                elif fleet.get("FleetState") != "submitted":
                    raise ResourceOutcomeUnknown("original EC2 Fleet failed to become active")
                await asyncio.sleep(1)
        worker = plan.bind_running_worker(fleet=fleet, original_template=version, membership=membership,
                                          reservation=reservation, now=self.clock())
        lease = record.lease.model_copy(update={"provider_resource_id": worker.instance_id})
        await self._advance(record, state.advance("worker_ready", worker=worker), current, lease=lease, phase="leased")
        return lease

    async def wait_for_initialized_root(self, worker, *, current, zone, timeout):
        """Keep the guest unopened while the original EC2 volume is restoring."""
        try:
            async with asyncio.timeout(timeout):
                while True:
                    receipt = await self.call("describe_volume_status", current, VolumeIds=[worker.volume_id])
                    statuses = receipt.get("VolumeStatuses", [])
                    if receipt.get("NextToken") or len(statuses) > 1:
                        raise ResourceConflict("original EC2 root initialization receipt differs")
                    if statuses:
                        status = statuses[0]
                        if status.get("VolumeId") != worker.volume_id or status.get("AvailabilityZone") != zone:
                            raise ResourceConflict("original EC2 root initialization receipt differs")
                        initialization_type = status.get("InitializationStatusDetails", {}).get("InitializationType")
                        details = status.get("VolumeStatus", {}).get("Details", [])
                        initialized = [item.get("Status") for item in details if item.get("Name") == "initialization-state"]
                        # Initialization telemetry can lag the volume's first visibility.
                        if (initialization_type not in (None, "provisioned-rate") or len(initialized) > 1):
                            raise ResourceConflict("original EC2 root initialization mode differs")
                        if initialization_type == "provisioned-rate" and initialized == ["completed"]:
                            return
                    await asyncio.sleep(1)
        except TimeoutError:
            raise ResourceOutcomeUnknown("original EC2 root initialization is unconfirmed") from None

    async def close(self, record, *, current):
        state = record.aws_ec2
        state.require_record(record)
        if record.phase != "releasing":
            raise ResourceConflict("original EC2 lease release intent is required")
        if state.stage == "template_pending":
            state = await self._recover_template(record, current)
        if state.stage == "fleet_pending":
            state = await self._recover_fleet(record, current)
        if state.stage == "template_declined":
            await self._advance(record, state.advance("retired"), current)
            return
        if state.stage in {"worker_ready", "fleet_ready"}:
            await self._advance(record, state.advance("fleet_closing"), current)
        attachments_confirmed = False
        if record.aws_ec2.stage == "fleet_closing":
            fleet = await self._original_fleet(state, current)
            fleet_state = fleet.get("FleetState")
            if fleet_state not in {"deleted", "deleted_terminating"}:
                result = await self.call("delete_fleets", current, FleetIds=[state.fleet_id], TerminateInstances=True)
                if (result.get("UnsuccessfulFleetDeletions")
                        or one(result, "SuccessfulFleetDeletions").get("FleetId") != state.fleet_id):
                    raise ResourceOutcomeUnknown("original EC2 Fleet deletion acknowledgement differs")
                fleet_state = (await self._original_fleet(state, current)).get("FleetState")
            if fleet_state == "deleted_terminating" and state.worker is not None:
                # Fleet state can lag the exact worker and its attachments. While
                # the Fleet is deleting, a missing instance is insufficient proof.
                state.worker.require_retired(**await self.retirement_facts(state.worker, current))
                attachments_confirmed = True
            elif fleet_state != "deleted":
                raise ResourceOutcomeUnknown("original EC2 Fleet retirement is unconfirmed")
            await self._advance(record, record.aws_ec2.advance("fleet_terminated"), current)
        if record.aws_ec2.stage == "fleet_terminated":
            if not attachments_confirmed:
                await self._require_removed_attachments(record.aws_ec2, current)
            await self._advance(record, record.aws_ec2.advance("fleet_closed"), current)
        first_template_close = record.aws_ec2.stage in {"template_ready", "fleet_declined", "fleet_closed"}
        if first_template_close:
            await self._advance(record, record.aws_ec2.advance("template_closing"), current)
        if record.aws_ec2.stage == "template_closing":
            if first_template_close or not await self._template_absent(state, current):
                result = await self.call("delete_launch_template", current, LaunchTemplateId=state.template_id)
                if result.get("LaunchTemplate", {}).get("LaunchTemplateId") != state.template_id:
                    raise ResourceOutcomeUnknown("original EC2 template deletion acknowledgement differs")
                if not await self._template_absent(state, current):
                    raise ResourceOutcomeUnknown("original EC2 launch template retirement is unconfirmed")
            await self._advance(record, record.aws_ec2.advance("retired"), current)

    async def _template_absent(self, state, current):
        result = await self.call("describe_launch_templates", current, LaunchTemplateIds=[state.template_id])
        if not result.get("NextToken") and result.get("LaunchTemplates") == []:
            return True
        template = one(result, "LaunchTemplates")
        if (template.get("LaunchTemplateId") != state.template_id
                or template.get("LaunchTemplateName") != "kestrel-visual-" + state.client_token):
            raise ResourceConflict("original EC2 launch template cleanup identity differs")
        return False

    async def _recover_template(self, record, current):
        state = record.aws_ec2
        name = "kestrel-visual-" + state.client_token
        result = await self.call("describe_launch_template_versions", current, LaunchTemplateName=name, Versions=["1"])
        template = one(result, "LaunchTemplateVersions")
        template_id, _ = self._original_template_data(state, template)
        state = state.advance("template_ready", template_id=template_id)
        await self._advance(record, state, current)
        return state

    @staticmethod
    def _original_template_data(state, template):
        name = "kestrel-visual-" + state.client_token
        template_id = template.get("LaunchTemplateId", "")
        data = template.get("LaunchTemplateData")
        if (not TEMPLATE_ID.fullmatch(template_id) or template.get("VersionNumber") != 1
                or (state.template_id is not None and state.template_id != template_id)
                or template.get("LaunchTemplateName") != name or _template_digest({
                    "ClientToken": state.client_token, "LaunchTemplateName": name,
                    "LaunchTemplateData": data,
                }) != state.plan_sha256):
            raise ResourceOutcomeUnknown("original EC2 launch template acknowledgement needs reconciliation")
        return template_id, data

    async def _recover_fleet(self, record, current):
        state = record.aws_ec2
        cursor = {}
        matched = []
        for _ in range(8):
            result = await self.call("describe_fleets", current, MaxResults=100, **cursor)
            matched.extend(fleet for fleet in result.get("Fleets", []) if fleet.get("ClientToken") == state.client_token)
            token = result.get("NextToken")
            if not token:
                break
            cursor = {"NextToken": token}
        else:
            raise ResourceOutcomeUnknown("original EC2 Fleet reconciliation exceeded its read bound")
        if len(matched) != 1 or not FLEET_ID.fullmatch(matched[0].get("FleetId", "")):
            raise ResourceOutcomeUnknown("original EC2 Fleet launch acknowledgement needs reconciliation")
        state = state.advance("fleet_ready", fleet_id=matched[0]["FleetId"])
        self._require_original_fleet(state, matched[0])
        await self._advance(record, state, current)
        return state

    async def _original_fleet(self, state, current):
        fleet = one(await self.call("describe_fleets", current, FleetIds=[state.fleet_id]), "Fleets")
        self._require_original_fleet(state, fleet)
        return fleet

    @staticmethod
    def _require_original_fleet(state, fleet):
        template = one(fleet, "LaunchTemplateConfigs").get("LaunchTemplateSpecification", {})
        if (fleet.get("FleetId") != state.fleet_id or fleet.get("Type") != "request"
                or fleet.get("ClientToken") != state.client_token
                or fleet.get("ValidUntil") != state.deadline or fleet.get("TerminateInstancesWithExpiration") is not True
                or {"Key": "KestrelVisualPilot", "Value": state.client_token} not in fleet.get("Tags", [])
                or template.get("LaunchTemplateId") != state.template_id or template.get("Version") != "1"):
            raise ResourceConflict("original EC2 Fleet cleanup identity differs")

    async def _require_removed_attachments(self, state, current):
        if state.worker is not None:
            state.worker.require_retired(**await self.retirement_facts(state.worker, current, fleet_terminated=True),
                                         fleet_terminated=True)
            return
        tags = [{"Name": "tag:KestrelVisualPilot", "Values": [state.client_token]}]
        response = await self.call("describe_launch_template_versions", current,
                                   LaunchTemplateId=state.template_id, Versions=["1"])
        _, data = self._original_template_data(state, one(response, "LaunchTemplateVersions"))
        interface = one(data, "NetworkInterfaces")
        group = one(interface, "Groups")
        # With no worker receipt there is no exact ENI ID. An interface in
        # the original network keeps retirement pending, even if it carries no tag.
        network = [{"Name": "subnet-id", "Values": [interface["SubnetId"]]},
                   {"Name": "group-id", "Values": [group]}]
        volumes = await self._attachment_pages("describe_volumes", "Volumes", current, Filters=tags)
        interfaces = await self._attachment_pages("describe_network_interfaces", "NetworkInterfaces",
                                                  current, Filters=network, MaxResults=5)
        if (volumes.get("NextToken") or volumes.get("Volumes") != []
                or interfaces.get("NextToken") or interfaces.get("NetworkInterfaces") != []):
            raise ResourceOutcomeUnknown("original EC2 attachment retirement is unconfirmed")

    async def retirement_facts(self, worker, current, *, fleet_terminated=False):
        lookup = worker.retirement_lookup_parameters()
        return {
            "instances": await self.call("describe_instances", current, instance_already_terminated=fleet_terminated,
                                         **lookup["DescribeInstances"]),
            "volumes": await self._attachment_pages("describe_volumes", "Volumes", current,
                                                    **lookup["DescribeVolumes"]),
            "interfaces": await self._attachment_pages("describe_network_interfaces", "NetworkInterfaces",
                                                       current, **lookup["DescribeNetworkInterfaces"]),
        }

    async def _attachment_pages(self, operation, field, current, **filters):
        cursor = {}
        for _ in range(8):
            response = await self.call(operation, current, **filters, **cursor)
            token = response.get("NextToken")
            if response.get(field) != [] or not token:
                return response
            cursor = {"NextToken": token}
        raise ResourceOutcomeUnknown("original EC2 attachment retirement pagination exceeded its read bound")
