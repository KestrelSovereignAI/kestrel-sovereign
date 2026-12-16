"""Request compilation for the opted-in, single-instance EC2 browser pilot.

This module has no AWS client. Compiling parameters neither dispatches a
mutation nor establishes worker readiness or acquisition authority.
"""

from base64 import b64encode
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal, ROUND_UP
import json
from math import ceil
import re

from kestrel_sdk.computer_use import EnvironmentLease, EnvironmentQuote, EnvironmentRequest
from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown, ResourceUnsupported

PROVIDER = "aws-ec2-browser"
PROFILE = "aws-ec2-browser-pilot-v1"
REGION = "us-east-1"
INSTANCE_TYPE = "c7g.xlarge"
PILOT_OPERATIONS = frozenset({"screenshot", "click", "type", "key", "scroll", "wait", "files"})
APPLIANCE_BROWSER_REPOSITORY = "kestrel-visual-browser"
ENROLLMENT_SIGNER_FILE = "/run/kestrel-ec2/enrollment-signer.pub"
ENROLLMENT_PORT = 41403
ROOT_GIB = 25  # The verified AL2023 ARM64 source has a 25 GiB XFS boot disk.
# Fully initialize the exact root snapshot before the bounded browser startup.
ROOT_INITIALIZATION_MIB_PER_SECOND = 300
MAX_PILOT_LIFETIME = timedelta(hours=2)
MAX_PILOT_COST = Decimal("2.00")
RETIREMENT_RESERVE = timedelta(minutes=5)
# Use the shortest calendar month for a conservative hourly storage bound.
MIN_MONTH_HOURS = Decimal(28 * 24)
USD_RESOLUTION = Decimal("0.000001")
# Existing VPC resources can retain their original eight-digit identifiers.
_NETWORK_ID_SUFFIX = r"(?:[0-9a-f]{8}|[0-9a-f]{17})"


def _startup_data(enrollment_public_key: bytes) -> str:
    config = {
        "write_files": [{
            "path": ENROLLMENT_SIGNER_FILE, "owner": "root:root", "permissions": "0600",
            "content": b64encode(enrollment_public_key).decode("ascii") + "\n",
        }],
        "runcmd": [
            ["systemctl", "start", "kestrel-ec2-enrollment.socket"],
        ],
    }
    return b64encode(("#cloud-config\n" + json.dumps(config, separators=(",", ":")) + "\n")
                     .encode("ascii")).decode("ascii")


@dataclass(frozen=True)
class AwsEc2PilotProfile:
    """Trusted host configuration for an operator-reviewed Linux appliance."""

    ami_id: str
    zone: str
    subnet_id: str
    security_group_id: str
    instance_profile_arn: str
    root_device: str
    image_digest: str
    root_snapshot_id: str
    appliance_sha256: str

    def __post_init__(self):
        patterns = {
            "ami_id": r"ami-[0-9a-f]{17}",
            "zone": REGION + r"[a-z]",
            "subnet_id": "subnet-" + _NETWORK_ID_SUFFIX,
            "security_group_id": "sg-" + _NETWORK_ID_SUFFIX,
            "instance_profile_arn": r"arn:aws:iam::[0-9]{12}:instance-profile/[\w+=,.@/-]+",
            "root_device": r"/dev/(?:sd|xvd)[a-z][0-9]?",
            "image_digest": r"sha256:[0-9a-f]{64}",
            "root_snapshot_id": r"snap-[0-9a-f]{17}",
            "appliance_sha256": r"[0-9a-f]{64}",
        }
        if any(not re.fullmatch(pattern, getattr(self, field), flags=re.ASCII)
               for field, pattern in patterns.items()):
            raise ValueError("invalid EC2 browser pilot profile")

    def require_ami(self, image: Mapping) -> None:
        """Check the facts returned by the original DescribeImages response."""
        owner = self.instance_profile_arn.split(":")[4]
        devices = image.get("BlockDeviceMappings", ())
        if (image.get("ImageId") != self.ami_id or image.get("OwnerId") != owner
                or image.get("State") != "available" or image.get("Architecture") != "arm64"
                or image.get("BootMode") != "uefi" or image.get("VirtualizationType") != "hvm"
                or image.get("EnaSupport") is not True
                or image.get("RootDeviceName") != self.root_device or image.get("RootDeviceType") != "ebs"
                or image.get("UsageOperation") != "RunInstances" or image.get("ProductCodes")
                or {"Key": "KestrelApplianceSha256", "Value": self.appliance_sha256} not in image.get("Tags", ())
                or len(devices) != 1 or devices[0].get("DeviceName") != self.root_device):
            raise ResourceUnsupported("EC2 browser pilot AMI identity or billing profile differs")
        ebs = devices[0].get("Ebs", {})
        if (ebs.get("SnapshotId") != self.root_snapshot_id
                or type(ebs.get("VolumeSize")) is not int or ebs["VolumeSize"] != ROOT_GIB):
            raise ResourceUnsupported("EC2 browser pilot AMI root snapshot differs")

    def require_network(self, subnet: Mapping, security_group: Mapping) -> None:
        """Require the selected subnet and a same-VPC, no-ingress group."""
        vpc = subnet.get("VpcId")
        owner = self.instance_profile_arn.split(":")[4]
        if (subnet.get("SubnetId") != self.subnet_id or subnet.get("State") != "available"
                or subnet.get("AvailabilityZone") != self.zone or subnet.get("OwnerId") != owner
                or subnet.get("AssignIpv6AddressOnCreation") is not False
                or not isinstance(vpc, str) or not re.fullmatch("vpc-" + _NETWORK_ID_SUFFIX, vpc)
                or security_group.get("GroupId") != self.security_group_id
                or security_group.get("OwnerId") != owner or security_group.get("VpcId") != vpc
                or security_group.get("IpPermissions") != []):
            raise ResourceUnsupported("EC2 browser pilot requires the original no-ingress VPC route")


@dataclass(frozen=True)
class AwsEc2PilotRates:
    compute_hourly_usd: Decimal
    ipv4_hourly_usd: Decimal
    storage_gib_month_usd: Decimal
    initialization_usd_per_gib: Decimal
    other_allowance_usd: Decimal
    valid_until: datetime

    def __post_init__(self):
        amounts = (self.compute_hourly_usd, self.ipv4_hourly_usd,
                   self.storage_gib_month_usd, self.initialization_usd_per_gib, self.other_allowance_usd)
        if (any(type(amount) is not Decimal or not amount.is_finite()
                or amount <= 0 or amount > MAX_PILOT_COST for amount in amounts)
                or self.valid_until.utcoffset() is None):
            raise ValueError("invalid EC2 browser pilot rates")

    @property
    def hourly_usd(self) -> Decimal:
        amount = (self.compute_hourly_usd + self.ipv4_hourly_usd
                  + self.storage_gib_month_usd * ROOT_GIB / MIN_MONTH_HOURS)
        return amount.quantize(USD_RESOLUTION, rounding=ROUND_UP)


@dataclass(frozen=True)
class AwsEc2PilotWorker:
    """Native identities captured before private attachment or retirement."""

    fleet_id: str
    instance_id: str
    volume_id: str
    interface_id: str
    account_id: str
    ami_id: str
    client_token: str
    deadline: datetime

    def require_original_lease(self, request: EnvironmentRequest, lease: EnvironmentLease) -> None:
        if (request.provider_id != PROVIDER or request.location != "remote" or request.region != REGION
                or request.digest() != self.client_token or lease.provider_id != PROVIDER
                or lease.location != "remote" or lease.request_id != request.request_id
                or lease.scope != request.scope or lease.provider_resource_id != self.instance_id
                or lease.expires_at > min(self.deadline, request.expires_at)):
            raise ResourceConflict("private SSM worker does not match the original environment lease")

    def management_node_parameters(self) -> dict:
        return {"Filters": [{"Key": "InstanceIds", "Values": [self.instance_id]}]}

    def require_online_management_node(self, result: Mapping, *, now: datetime) -> None:
        """Confirm SSM reachability for the original EC2 instance before TLS."""
        nodes = result.get("InstanceInformationList", ())
        if (result.get("NextToken") or len(nodes) != 1
                or nodes[0].get("InstanceId") != self.instance_id
                or nodes[0].get("ResourceType") != "EC2Instance"
                or nodes[0].get("PlatformType") != "Linux"
                or nodes[0].get("PingStatus") != "Online"
                or now.utcoffset() is None or now >= self.deadline):
            raise ResourceUnsupported("EC2 browser pilot management node is unconfirmed")

    def retirement_lookup_parameters(self) -> dict:
        """Use exact filters so empty results can attest attachment absence."""
        return {
            "DescribeInstances": {"InstanceIds": [self.instance_id]},
            "DescribeVolumes": {"Filters": [{"Name": "volume-id", "Values": [self.volume_id]}]},
            "DescribeNetworkInterfaces": {
                "Filters": [{"Name": "network-interface-id", "Values": [self.interface_id]}],
                "MaxResults": 5,
            },
        }

    def require_retired(self, *, instances: Mapping, volumes: Mapping, interfaces: Mapping,
                        fleet_terminated: bool = False) -> None:
        """Validate original lookup results after release or Fleet expiration."""
        reservations = instances.get("Reservations", ())
        original = reservations[0].get("Instances", ()) if len(reservations) == 1 else ()
        visible_termination = (len(original) == 1 and reservations[0].get("OwnerId") == self.account_id
                and original[0].get("InstanceId") == self.instance_id
                and original[0].get("ImageId") == self.ami_id
                and {"Key": "KestrelVisualPilot", "Value": self.client_token} in original[0].get("Tags", ())
                and original[0].get("State", {}).get("Name") == "terminated")
        if (instances.get("NextToken") or not (visible_termination or (fleet_terminated and reservations == []))
                or volumes.get("NextToken") or volumes.get("Volumes") != []
                or interfaces.get("NextToken") or interfaces.get("NetworkInterfaces") != []):
            raise ResourceOutcomeUnknown("original EC2 instance or attachment retirement is unconfirmed")


@dataclass(frozen=True)
class AwsEc2PilotLaunch:
    profile: AwsEc2PilotProfile
    fleet_deadline: datetime
    client_token: str
    compute_hourly_usd: Decimal
    upper_cost_usd: Decimal
    enrollment_public_key: bytes

    def __post_init__(self):
        if type(self.enrollment_public_key) is not bytes or len(self.enrollment_public_key) != 32:
            raise ResourceUnsupported("one original Ed25519 guest enrollment public key is required")

    def launch_template_parameters(self) -> dict:
        """Bind the approved appliance to a unique EC2 launch template."""
        profile = self.profile
        tags = [
            {"Key": "KestrelVisualPilot", "Value": self.client_token},
            {"Key": "KestrelExpiresAt", "Value": self.fleet_deadline.isoformat()},
        ]
        template = {
            "ImageId": profile.ami_id,
            "InstanceType": INSTANCE_TYPE,
            "Placement": {"AvailabilityZone": profile.zone},
            "IamInstanceProfile": {"Arn": profile.instance_profile_arn},
            "UserData": _startup_data(self.enrollment_public_key),
            "NetworkInterfaces": [{
                "DeviceIndex": 0,
                "SubnetId": profile.subnet_id,
                "Groups": [profile.security_group_id],
                "AssociatePublicIpAddress": True,
                "DeleteOnTermination": True,
            }],
            "MetadataOptions": {"HttpEndpoint": "enabled", "HttpTokens": "required",
                                "HttpPutResponseHopLimit": 1, "InstanceMetadataTags": "disabled"},
            "BlockDeviceMappings": [{
                "DeviceName": profile.root_device,
                "Ebs": {
                    "VolumeType": "gp3", "VolumeSize": ROOT_GIB, "SnapshotId": profile.root_snapshot_id,
                    "VolumeInitializationRate": ROOT_INITIALIZATION_MIB_PER_SECOND,
                    "Encrypted": True, "DeleteOnTermination": True,
                },
            }],
            "InstanceInitiatedShutdownBehavior": "terminate",
            "DisableApiTermination": False,
            "TagSpecifications": [
                # The AWS-managed Fleet service role cannot tag ENIs at launch.
                {"ResourceType": "instance", "Tags": tags},
                {"ResourceType": "volume", "Tags": [tag.copy() for tag in tags]},
            ],
        }
        return {"ClientToken": self.client_token,
                "LaunchTemplateName": "kestrel-visual-" + self.client_token,
                "LaunchTemplateData": template}

    def _original_template_id(self, template: Mapping) -> str:
        requested = self.launch_template_parameters()
        template_id = template.get("LaunchTemplateId")
        if (not isinstance(template_id, str) or not re.fullmatch(r"lt-[0-9a-f]{17}", template_id)
                or template.get("LaunchTemplateName") != requested["LaunchTemplateName"]
                or type(template.get("VersionNumber")) is not int or template["VersionNumber"] != 1
                or template.get("LaunchTemplateData") != requested["LaunchTemplateData"]):
            raise ResourceUnsupported("EC2 browser pilot requires the original immutable launch template")
        return template_id

    def fleet_parameters(self, template: Mapping) -> dict:
        """One on-demand instance with an expiry enforced by EC2 itself."""
        template_id = self._original_template_id(template)
        price = format(self.compute_hourly_usd, "f")
        if "." in price:
            price = price.rstrip("0").rstrip(".")
        return {
            "ClientToken": self.client_token,
            "Type": "request",
            "ValidUntil": self.fleet_deadline,
            "TerminateInstancesWithExpiration": True,
            "OnDemandOptions": {"MaxTotalPrice": price},
            "TargetCapacitySpecification": {
                "TotalTargetCapacity": 1,
                "OnDemandTargetCapacity": 1,
                "SpotTargetCapacity": 0,
                "DefaultTargetCapacityType": "on-demand",
            },
            "LaunchTemplateConfigs": [{
                "LaunchTemplateSpecification": {"LaunchTemplateId": template_id, "Version": "1"},
            }],
            "TagSpecifications": [{
                "ResourceType": "fleet",
                "Tags": [{"Key": "KestrelVisualPilot", "Value": self.client_token}],
            }],
        }

    def validate_active_fleet(self, fleet: Mapping, *, original_template: Mapping, now: datetime) -> str:
        """Require the original AWS deadline before opening the worker channel."""
        planned = self.fleet_parameters(original_template)
        fleet_id = fleet.get("FleetId")
        capacity = fleet.get("TargetCapacitySpecification", {})
        configurations = fleet.get("LaunchTemplateConfigs", ())
        template = (configurations[0].get("LaunchTemplateSpecification", {})
                    if len(configurations) == 1 else {})
        if (not isinstance(fleet_id, str) or not re.fullmatch(
                r"fleet-[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}", fleet_id)
                or fleet.get("FleetState") != "active" or now.utcoffset() is None
                or now >= self.fleet_deadline
                or {"Key": "KestrelVisualPilot", "Value": self.client_token} not in fleet.get("Tags", ())
                or fleet.get("Type") != planned["Type"]
                or fleet.get("ValidUntil") != planned["ValidUntil"]
                or fleet.get("TerminateInstancesWithExpiration") is not True
                or fleet.get("OnDemandOptions", {}).get("MaxTotalPrice")
                != planned["OnDemandOptions"]["MaxTotalPrice"]
                or any(capacity.get(key) != value
                       for key, value in planned["TargetCapacitySpecification"].items())
                or capacity.get("TargetCapacityUnitType", "units") != "units"
                or len(configurations) != 1 or configurations[0].get("Overrides")
                or any(template.get(key) != value for key, value in
                       planned["LaunchTemplateConfigs"][0]["LaunchTemplateSpecification"].items())
                or template.get("LaunchTemplateName", "kestrel-visual-" + self.client_token)
                != "kestrel-visual-" + self.client_token):
            raise ResourceUnsupported("EC2 browser pilot independent termination deadline is unconfirmed")
        return fleet_id

    def validate_running_instance(self, reservation: Mapping, *, fleet_instance_id: str) -> str:
        """Return the ID of the original EC2 instance from native inspection."""
        instances = reservation.get("Instances", ())
        if len(instances) != 1 or reservation.get("OwnerId") != self.profile.instance_profile_arn.split(":")[4]:
            raise ResourceUnsupported("EC2 browser pilot did not retain a single original instance")
        instance = instances[0]
        instance_id = instance.get("InstanceId")
        tags = {(tag["Key"], tag["Value"]) for tag in instance.get("Tags", ())}
        expected_tags = {("KestrelVisualPilot", self.client_token), ("KestrelExpiresAt", self.fleet_deadline.isoformat())}
        if (not isinstance(instance_id, str) or not re.fullmatch(r"i-[0-9a-f]{17}", instance_id)
                or instance_id != fleet_instance_id or not expected_tags <= tags
                or instance.get("ImageId") != self.profile.ami_id or instance.get("InstanceType") != INSTANCE_TYPE
                or instance.get("Architecture") != "arm64" or instance.get("State", {}).get("Name") != "running"
                or instance.get("Placement", {}).get("AvailabilityZone") != self.profile.zone
                or instance.get("SubnetId") != self.profile.subnet_id
                or instance.get("IamInstanceProfile", {}).get("Arn") != self.profile.instance_profile_arn):
            raise ResourceUnsupported("EC2 browser pilot instance identity differs")

        attachments = instance.get("BlockDeviceMappings", ())
        interfaces = instance.get("NetworkInterfaces", ())
        metadata = instance.get("MetadataOptions", {})
        if (len(attachments) != 1 or attachments[0].get("DeviceName") != self.profile.root_device
                or attachments[0].get("Ebs", {}).get("DeleteOnTermination") is not True
                or len(interfaces) != 1 or interfaces[0].get("SubnetId") != self.profile.subnet_id
                or [group.get("GroupId") for group in interfaces[0].get("Groups", [])]
                != [self.profile.security_group_id]
                or interfaces[0].get("Attachment", {}).get("DeleteOnTermination") is not True
                or metadata.get("State") != "applied" or metadata.get("HttpTokens") != "required"
                or metadata.get("HttpPutResponseHopLimit") != 1):
            raise ResourceUnsupported("EC2 browser pilot attachment or metadata policy differs")
        return instance_id

    def bind_running_worker(
        self, *, fleet: Mapping, original_template: Mapping, membership: Mapping,
        reservation: Mapping, now: datetime,
    ) -> AwsEc2PilotWorker:
        """Capture the only permitted worker and its original cleanup targets."""
        fleet_id = self.validate_active_fleet(fleet, original_template=original_template, now=now)
        members = membership.get("ActiveInstances", ())
        if (membership.get("FleetId") != fleet_id or membership.get("NextToken")
                or len(members) != 1 or members[0].get("InstanceType") != INSTANCE_TYPE
                or members[0].get("SpotInstanceRequestId")):
            raise ResourceUnsupported("EC2 browser pilot Fleet membership differs")
        instance_id = self.validate_running_instance(reservation, fleet_instance_id=members[0].get("InstanceId"))
        instance = reservation["Instances"][0]
        volume_id = instance["BlockDeviceMappings"][0]["Ebs"].get("VolumeId")
        interface = instance["NetworkInterfaces"][0]
        interface_id = interface.get("NetworkInterfaceId")
        if (not isinstance(volume_id, str) or not re.fullmatch(r"vol-[0-9a-f]{17}", volume_id)
                or not isinstance(interface_id, str) or not re.fullmatch(r"eni-[0-9a-f]{17}", interface_id)
                or interface.get("Ipv6Addresses") or interface.get("Ipv6Prefixes")):
            raise ResourceUnsupported("EC2 browser pilot original attachment IDs differ")
        return AwsEc2PilotWorker(fleet_id, instance_id, volume_id, interface_id,
                                 reservation["OwnerId"], self.profile.ami_id, self.client_token, self.fleet_deadline)


def pilot_limits(request, profile, rates, *, approved_until, now):
    if (request.provider_id != PROVIDER or request.profile_id != PROFILE
            or request.location != "remote" or request.surface != "browser"
            or request.region != REGION
            or request.image != f"{APPLIANCE_BROWSER_REPOSITORY}@{profile.image_digest}"
            or not request.required_capabilities <= PILOT_OPERATIONS):
        raise ResourceUnsupported("request does not match the approved EC2 browser pilot")
    # Round the Fleet expiry timestamp down so AWS is asked to begin
    # termination no later than the accepted session deadline.
    fleet_deadline = request.expires_at.astimezone(UTC).replace(microsecond=0)
    if (approved_until.utcoffset() is None or now.utcoffset() is None
            or not request.requested_at <= now < request.expires_at <= approved_until
            or request.expires_at > approved_until - RETIREMENT_RESERVE
            or approved_until > request.requested_at + MAX_PILOT_LIFETIME
            or rates.valid_until < approved_until
            or now + timedelta(seconds=request.ready_timeout_seconds) >= fleet_deadline):
        raise ResourceUnsupported("EC2 browser pilot authority, rates or readiness window expired")
    billed_seconds = max(60, ceil((approved_until - request.requested_at).total_seconds()))
    hourly_usd = rates.hourly_usd
    # AWS charges per GiB of snapshot data. The full root size is an upper bound.
    initialization = rates.initialization_usd_per_gib * ROOT_GIB
    upper_cost = (hourly_usd * billed_seconds / 3600 + initialization + rates.other_allowance_usd).quantize(
        USD_RESOLUTION, rounding=ROUND_UP)
    if (hourly_usd > request.max_hourly_cost_usd or
            upper_cost > min(request.max_total_cost_usd, MAX_PILOT_COST)):
        raise ResourceUnsupported("EC2 browser pilot cost exceeds the accepted ceiling")
    return fleet_deadline, hourly_usd, upper_cost


def compile_aws_ec2_pilot_launch(
    request: EnvironmentRequest,
    quote: EnvironmentQuote,
    profile: AwsEc2PilotProfile,
    rates: AwsEc2PilotRates,
    *,
    described_ami: Mapping,
    described_subnet: Mapping,
    described_security_group: Mapping,
    enrollment_public_key: bytes,
    approved_until: datetime,
    now: datetime,
) -> AwsEc2PilotLaunch:
    """Bind one accepted remote request to its EC2 identity and cost ceiling."""
    fleet_deadline, hourly_usd, upper_cost = pilot_limits(
        request, profile, rates, approved_until=approved_until, now=now)
    profile.require_ami(described_ami)
    profile.require_network(described_subnet, described_security_group)
    request_digest = request.digest()
    if (quote.request_id != request.request_id or quote.request_sha256 != request_digest
            or quote.scope != request.scope or quote.provider_id != PROVIDER
            or quote.location != "remote" or quote.region != REGION
            or not now < quote.expires_at <= request.expires_at
            or quote.hourly_cost_usd != hourly_usd or quote.estimated_total_cost_usd != upper_cost
            or not quote.capabilities.cpu_only or quote.capabilities.profile_persistence
            or "browser" not in quote.capabilities.surfaces
            or not request.required_capabilities <= quote.capabilities.operations <= PILOT_OPERATIONS):
        raise ResourceUnsupported("EC2 browser pilot quote no longer binds the original request and rates")
    # Persist the exact template, fleet parameters and original acceptance
    # before dispatch. Scope stays in the canonical digest, off AWS tags.
    return AwsEc2PilotLaunch(profile, fleet_deadline, request_digest, rates.compute_hourly_usd, upper_cost,
                            enrollment_public_key)
