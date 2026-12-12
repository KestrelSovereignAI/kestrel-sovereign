from base64 import b64decode
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import json

import pytest
from kestrel_sdk.computer_use import EnvironmentCapabilities, EnvironmentQuote, EnvironmentRequest
from kestrel_sdk.resources import ResourceOutcomeUnknown, ResourceScope, ResourceUnsupported

from kestrel_sovereign.visual_computer.aws_ec2_launch import (
    APPLIANCE_BROWSER_REPOSITORY,
    ENROLLMENT_SIGNER_FILE,
    AwsEc2PilotProfile,
    AwsEc2PilotRates,
    INSTANCE_TYPE,
    PROFILE,
    PROVIDER,
    REGION,
    RETIREMENT_RESERVE,
    compile_aws_ec2_pilot_launch,
)

TEMPLATE = "lt-" + "a" * 17
FLEET = "fleet-11111111-1111-1111-1111-111111111111"


def original_template(launch):
    request = launch.launch_template_parameters()
    return {"LaunchTemplateId": TEMPLATE, "VersionNumber": 1,
            "LaunchTemplateName": request["LaunchTemplateName"], "LaunchTemplateData": request["LaunchTemplateData"]}


@pytest.fixture
def pilot():
    now = datetime(2026, 11, 21, 16, 30, tzinfo=UTC)
    deadline = now + timedelta(hours=2)
    profile = AwsEc2PilotProfile(
        ami_id="ami-" + "a" * 17, zone=REGION + "a",
        subnet_id="subnet-" + "b" * 17, security_group_id="sg-" + "c" * 17,
        instance_profile_arn="arn:aws:iam::123456789012:instance-profile/visual-pilot",
        root_device="/dev/sda1", image_digest="sha256:" + "d" * 64,
        root_snapshot_id="snap-" + "e" * 17, appliance_sha256="f" * 64,
    )
    request = EnvironmentRequest(
        request_id="pilot-one", scope=ResourceScope(tenant_id="tenant", principal_id="owner", agent_id="kite"),
        provider_id=PROVIDER, profile_id=PROFILE, image=APPLIANCE_BROWSER_REPOSITORY + "@" + profile.image_digest,
        surface="browser", required_capabilities=frozenset({"screenshot", "type", "files"}),
        location="remote", region=REGION, requested_at=now, expires_at=now + timedelta(minutes=15),
        idle_ttl_seconds=300, ready_timeout_seconds=30,
        max_hourly_cost_usd=Decimal("0.20"), max_total_cost_usd=Decimal("2.00"),
    )
    rates = AwsEc2PilotRates(
        compute_hourly_usd=Decimal("0.145"), ipv4_hourly_usd=Decimal("0.005"),
        storage_gib_month_usd=Decimal("0.08"), initialization_usd_per_gib=Decimal("0.0036"),
        other_allowance_usd=Decimal("0.24"),
        valid_until=deadline,
    )
    quote = EnvironmentQuote(
        quote_id="quote-one", request_id=request.request_id, request_sha256=request.digest(),
        scope=request.scope, provider_id=PROVIDER, location="remote", region=REGION,
        expires_at=now + timedelta(minutes=1), hourly_cost_usd=Decimal("0.152977"),
        estimated_total_cost_usd=Decimal("0.635954"), capabilities=EnvironmentCapabilities(
            provider_id=PROVIDER, location="remote", surfaces=frozenset({"browser"}),
            operations=request.required_capabilities,
        ),
    )
    described = {
        "ImageId": profile.ami_id, "OwnerId": "123456789012", "State": "available",
        "Architecture": "arm64", "RootDeviceName": profile.root_device, "RootDeviceType": "ebs",
        "BootMode": "uefi", "VirtualizationType": "hvm", "EnaSupport": True,
        "UsageOperation": "RunInstances", "ProductCodes": [],
        "Tags": [{"Key": "KestrelApplianceSha256", "Value": profile.appliance_sha256}],
        "BlockDeviceMappings": [{"DeviceName": profile.root_device,
                                 "Ebs": {"VolumeSize": 25, "SnapshotId": profile.root_snapshot_id}}],
    }
    subnet = {"SubnetId": profile.subnet_id, "State": "available", "AvailabilityZone": profile.zone,
              "OwnerId": "123456789012", "VpcId": "vpc-" + "e" * 17,
              "AssignIpv6AddressOnCreation": False}
    security_group = {"GroupId": profile.security_group_id, "OwnerId": subnet["OwnerId"],
                      "VpcId": subnet["VpcId"], "IpPermissions": []}
    return {"request": request, "quote": quote, "profile": profile, "rates": rates,
            "described_ami": described, "described_subnet": subnet,
            "described_security_group": security_group, "approved_until": deadline, "now": now,
            "enrollment_public_key": bytes(range(32))}


def test_single_instance_launch_and_expiry(pilot):
    launch = compile_aws_ec2_pilot_launch(**pilot)
    template = launch.launch_template_parameters()
    parameters = template["LaunchTemplateData"]
    assert {tag["ResourceType"] for tag in parameters["TagSpecifications"]} == {"instance", "volume"}
    fleet = launch.fleet_parameters(original_template(launch))
    assert parameters["InstanceType"] == INSTANCE_TYPE
    assert fleet["TargetCapacitySpecification"] == {
        "TotalTargetCapacity": 1, "OnDemandTargetCapacity": 1,
        "SpotTargetCapacity": 0, "DefaultTargetCapacityType": "on-demand",
    }
    assert fleet["ClientToken"] == template["ClientToken"] == pilot["request"].digest() == launch.client_token
    assert fleet["Type"] == "request"
    assert fleet["TerminateInstancesWithExpiration"] is True
    assert fleet["OnDemandOptions"] == {"MaxTotalPrice": "0.145"}
    assert fleet["ValidUntil"] == pilot["request"].expires_at
    assert fleet["ValidUntil"] <= pilot["approved_until"] - RETIREMENT_RESERVE
    assert parameters["Placement"] == {"AvailabilityZone": pilot["profile"].zone}
    assert parameters["InstanceInitiatedShutdownBehavior"] == "terminate"
    assert parameters["DisableApiTermination"] is False
    assert parameters["NetworkInterfaces"][0]["DeleteOnTermination"] is True
    assert parameters["MetadataOptions"]["HttpTokens"] == "required"
    assert parameters["MetadataOptions"]["HttpPutResponseHopLimit"] == 1
    assert parameters["BlockDeviceMappings"][0]["Ebs"] == {
        "VolumeType": "gp3", "VolumeSize": 25, "Encrypted": True, "DeleteOnTermination": True,
        "SnapshotId": pilot["profile"].root_snapshot_id, "VolumeInitializationRate": 300,
    }
    assert all({"Key": "KestrelExpiresAt", "Value": launch.fleet_deadline.isoformat()} in tags["Tags"]
               for tags in parameters["TagSpecifications"])
    assert launch.upper_cost_usd == Decimal("0.635954")
    parameters["TagSpecifications"][0]["Tags"][0]["Value"] = "foreign"
    tags = launch.launch_template_parameters()["LaunchTemplateData"]["TagSpecifications"][0]["Tags"]
    assert tags[0]["Value"] == launch.client_token


@pytest.mark.parametrize("update", [
    {"provider_id": "local-docker-browser"}, {"region": "us-west-2"},
    {"profile_id": "foreign"}, {"location": "local"}, {"surface": "desktop"},
    {"image": "visual-worker@sha256:" + "0" * 64},
    {"required_capabilities": frozenset({"screenshot", "exec"})},
    {"required_capabilities": frozenset({"screenshot", "takeover"})},
    {"max_total_cost_usd": Decimal("0.54")}, {"max_hourly_cost_usd": Decimal("0.15")},
])
def test_declines_request_outside_approved_profile_and_cost(pilot, update):
    pilot["request"] = pilot["request"].model_copy(update=update)
    with pytest.raises(ResourceUnsupported):
        compile_aws_ec2_pilot_launch(**pilot)


@pytest.mark.parametrize("update", [
    {"OwnerId": "999999999999"}, {"State": "pending"}, {"Architecture": "x86_64"},
    {"BootMode": "legacy-bios"}, {"EnaSupport": False}, {"Tags": []},
    {"ProductCodes": [{"ProductCodeId": "paid", "ProductCodeType": "marketplace"}]},
    {"BlockDeviceMappings": []},
    {"BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 26, "SnapshotId": "snap-" + "e" * 17}}]},
    {"BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 25, "SnapshotId": "snap-" + "1" * 17}}]},
])
def test_declines_unapproved_or_extra_charge_ami(pilot, update):
    pilot["described_ami"].update(update)
    with pytest.raises(ResourceUnsupported, match="AMI"):
        compile_aws_ec2_pilot_launch(**pilot)


def test_declines_short_rate_window_and_late_start(pilot):
    stale_rates = replace(pilot["rates"], valid_until=pilot["now"])
    with pytest.raises(ResourceUnsupported, match="expired"):
        compile_aws_ec2_pilot_launch(**{**pilot, "rates": stale_rates})
    late_start = pilot["request"].expires_at - timedelta(seconds=30)
    with pytest.raises(ResourceUnsupported, match="expired"):
        compile_aws_ec2_pilot_launch(**{**pilot, "now": late_start})
    with pytest.raises(ResourceUnsupported, match="expired"):
        compile_aws_ec2_pilot_launch(**{**pilot, "approved_until": pilot["approved_until"] + timedelta(seconds=1)})


def test_hard_pilot_limit_cannot_be_raised_by_the_request(pilot):
    rates = replace(pilot["rates"], other_allowance_usd=Decimal("1.70"))
    request = pilot["request"].model_copy(update={"max_total_cost_usd": Decimal("10.00")})
    with pytest.raises(ResourceUnsupported, match="cost"):
        compile_aws_ec2_pilot_launch(**{**pilot, "request": request, "rates": rates})


@pytest.mark.parametrize("update", [
    {"request_id": "foreign"},
    {"request_sha256": "0" * 64},
    {"estimated_total_cost_usd": Decimal("0.53")},
    {"hourly_cost_usd": Decimal("0.16")},
    {"region": "us-west-2"},
])
def test_quote_must_match_approved_request_and_price(pilot, update):
    pilot["quote"] = pilot["quote"].model_copy(update=update)
    with pytest.raises(ResourceUnsupported, match="quote no longer binds"):
        compile_aws_ec2_pilot_launch(**pilot)


def test_expired_quote_refuses_a_still_live_request(pilot):
    pilot["now"] = pilot["quote"].expires_at
    with pytest.raises(ResourceUnsupported, match="quote no longer binds"):
        compile_aws_ec2_pilot_launch(**pilot)


@pytest.mark.parametrize(("target", "update"), [
    ("described_subnet", {"AssignIpv6AddressOnCreation": True}),
    ("described_subnet", {"AvailabilityZone": REGION + "b"}),
    ("described_security_group", {"VpcId": "vpc-" + "0" * 17}),
    ("described_security_group", {"OwnerId": "999999999999"}),
    ("described_security_group", {"IpPermissions": [{"IpProtocol": "-1"}]}),
    ("described_security_group", {"IpPermissions": None}),
    ("described_subnet", {"VpcId": "vpc-" + "e" * 9}),
])
def test_declines_foreign_or_ingress_enabled_network(pilot, target, update):
    pilot[target].update(update)
    with pytest.raises(ResourceUnsupported, match="no-ingress VPC route"):
        compile_aws_ec2_pilot_launch(**pilot)


@pytest.mark.parametrize("group_digits", (8, 17))
def test_launch_accepts_a_legacy_subnet_and_vpc_with_an_exact_security_group(pilot, group_digits):
    profile = replace(pilot["profile"], subnet_id="subnet-" + "b" * 8, security_group_id="sg-" + "c" * group_digits)
    pilot["profile"] = profile
    pilot["described_subnet"].update(SubnetId=profile.subnet_id, VpcId="vpc-" + "e" * 8)
    pilot["described_security_group"].update(GroupId=profile.security_group_id, VpcId="vpc-" + "e" * 8)
    launch = compile_aws_ec2_pilot_launch(**pilot)
    network, = launch.launch_template_parameters()["LaunchTemplateData"]["NetworkInterfaces"]
    assert network["SubnetId"] == profile.subnet_id
    assert network["Groups"] == [profile.security_group_id]


@pytest.mark.parametrize("compute_rate", (Decimal("0.145"), Decimal("0.1450000000")))
def test_launch_serializes_with_the_native_ec2_model_offline(pilot, compute_rate):
    session = pytest.importorskip("botocore.session").get_session()
    serializer_factory = pytest.importorskip("botocore.serialize").create_serializer
    ec2 = session.get_service_model("ec2")
    serialize = serializer_factory(ec2.metadata["protocol"]).serialize_to_request
    rates = replace(pilot["rates"], compute_hourly_usd=compute_rate)
    launch = compile_aws_ec2_pilot_launch(**{**pilot, "rates": rates})
    template = serialize(launch.launch_template_parameters(), ec2.operation_model("CreateLaunchTemplate"))["body"]
    fleet = serialize(launch.fleet_parameters(original_template(launch)), ec2.operation_model("CreateFleet"))["body"]
    assert template["Action"] == "CreateLaunchTemplate"
    assert template["ClientToken"] == fleet["ClientToken"] == launch.client_token
    assert template["LaunchTemplateData.NetworkInterface.1.AssociatePublicIpAddress"] == "true"
    assert template["LaunchTemplateData.BlockDeviceMapping.1.Ebs.DeleteOnTermination"] == "true"
    header, data = b64decode(template["LaunchTemplateData.UserData"]).split(b"\n", 1)
    assert header == b"#cloud-config"
    config = json.loads(data)
    signer, = config["write_files"]
    assert signer["path"] == ENROLLMENT_SIGNER_FILE
    assert signer["owner"] == "root:root" and signer["permissions"] == "0600"
    assert b64decode(signer["content"].rstrip(), validate=True) == pilot["enrollment_public_key"]
    assert config["runcmd"] == [
        ["systemctl", "start", "kestrel-ec2-enrollment.socket"],
    ]
    assert fleet["Action"] == "CreateFleet"
    assert fleet["Type"] == "request"
    assert fleet["TerminateInstancesWithExpiration"] == "true"
    assert fleet["OnDemandOptions.MaxTotalPrice"] == "0.145"
    assert fleet["ValidUntil"] == "2026-11-21T16:45:00Z"
    assert fleet["TargetCapacitySpecification.TotalTargetCapacity"] == 1


@pytest.fixture
def native_instance(pilot):
    launch = compile_aws_ec2_pilot_launch(**pilot)
    parameters = launch.launch_template_parameters()["LaunchTemplateData"]
    return launch, {
        "InstanceId": "i-" + "1" * 17,
        "ImageId": parameters["ImageId"],
        "InstanceType": parameters["InstanceType"],
        "Tags": parameters["TagSpecifications"][0]["Tags"],
        "Architecture": "arm64",
        "State": {"Name": "running"},
        "Placement": parameters["Placement"],
        "SubnetId": pilot["profile"].subnet_id,
        "IamInstanceProfile": parameters["IamInstanceProfile"],
        "BlockDeviceMappings": [{"DeviceName": pilot["profile"].root_device,
                                 "Ebs": {"DeleteOnTermination": True, "VolumeId": "vol-" + "2" * 17}}],
        "NetworkInterfaces": [{"SubnetId": pilot["profile"].subnet_id,
                               "NetworkInterfaceId": "eni-" + "3" * 17,
                               "Groups": [{"GroupId": pilot["profile"].security_group_id}],
                               "Attachment": {"DeleteOnTermination": True}}],
        "MetadataOptions": {"State": "applied", **parameters["MetadataOptions"]},
    }


def test_original_native_instance_is_bound_to_launch(native_instance):
    launch, instance = native_instance
    original = instance["InstanceId"]
    reservation = {"OwnerId": "123456789012", "Instances": [instance]}
    assert launch.validate_running_instance(reservation, fleet_instance_id=original) == original
    with pytest.raises(ResourceUnsupported, match="single original"):
        launch.validate_running_instance({**reservation, "Instances": [instance, instance]}, fleet_instance_id=original)


@pytest.mark.parametrize("change", [
    {"InstanceId": "i-" + "2" * 17}, {"Tags": []}, {"State": {"Name": "pending"}},
    {"NetworkInterfaces": []}, {"BlockDeviceMappings": []},
    {"MetadataOptions": {"State": "applied", "HttpTokens": "optional"}},
])
def test_running_instance_does_not_validate_without_policy_and_lineage(native_instance, change):
    launch, instance = native_instance
    with pytest.raises(ResourceUnsupported):
        launch.validate_running_instance(
            {"OwnerId": "123456789012", "Instances": [{**instance, **change}]},
            fleet_instance_id=instance["InstanceId"])


def description(launch):
    request = launch.fleet_parameters(original_template(launch))
    return {field: request[field] for field in (
        "Type", "ValidUntil", "TerminateInstancesWithExpiration", "OnDemandOptions",
        "TargetCapacitySpecification", "LaunchTemplateConfigs"
    )} | {"FleetId": FLEET, "FleetState": "active", "Tags": request["TagSpecifications"][0]["Tags"]}


def test_worker_deadline_requires_the_active_fleet_and_original_template(pilot):
    launch = compile_aws_ec2_pilot_launch(**pilot)
    facts = description(launch)
    template = original_template(launch)
    assert launch.validate_active_fleet(facts, original_template=template, now=pilot["now"]) == FLEET
    with pytest.raises(ResourceUnsupported, match="termination deadline"):
        launch.validate_active_fleet(facts, original_template=template, now=launch.fleet_deadline)


@pytest.mark.parametrize("change", [
    {"TerminateInstancesWithExpiration": False}, {"ValidUntil": None}, {"FleetState": "submitted"},
    {"Type": "maintain"}, {"Tags": []}, {"TargetCapacitySpecification": {"TotalTargetCapacity": 2}},
    {"OnDemandOptions": {"MaxTotalPrice": "2.00"}},
    {"LaunchTemplateConfigs": [{"LaunchTemplateSpecification": {"LaunchTemplateId": TEMPLATE, "Version": "$Latest"}}]},
])
def test_worker_deadline_refuses_unverified_native_expiry(pilot, change):
    launch = compile_aws_ec2_pilot_launch(**pilot)
    with pytest.raises(ResourceUnsupported, match="termination deadline"):
        launch.validate_active_fleet(
            {**description(launch), **change}, original_template=original_template(launch), now=pilot["now"])


def test_fleet_cannot_launch_an_unverified_or_newer_template(pilot):
    launch = compile_aws_ec2_pilot_launch(**pilot)
    template = original_template(launch)
    with pytest.raises(ResourceUnsupported, match="immutable launch template"):
        launch.fleet_parameters({**template, "VersionNumber": 2})
    template["LaunchTemplateData"]["BlockDeviceMappings"][0]["Ebs"]["DeleteOnTermination"] = False
    with pytest.raises(ResourceUnsupported, match="immutable launch template"):
        launch.fleet_parameters(template)


def test_session_cannot_overlap_asynchronous_termination_reserve(pilot):
    request = pilot["request"].model_copy(update={"expires_at": pilot["approved_until"]})
    with pytest.raises(ResourceUnsupported, match="expired"):
        compile_aws_ec2_pilot_launch(**{**pilot, "request": request})


def test_fleet_rounds_deadline_down_and_reserves_startup_before_that_deadline(pilot):
    request = pilot["request"].model_copy(update={
        "expires_at": pilot["request"].expires_at + timedelta(microseconds=500_000),
    })
    quote = pilot["quote"].model_copy(update={
        "request_sha256": request.digest(), "expires_at": request.expires_at,
    })
    pilot.update(request=request, quote=quote)
    launch = compile_aws_ec2_pilot_launch(**pilot)
    assert launch.fleet_deadline == request.expires_at.replace(microsecond=0)
    now = launch.fleet_deadline - timedelta(seconds=request.ready_timeout_seconds)
    compile_aws_ec2_pilot_launch(**{**pilot, "now": now - timedelta(microseconds=1)})
    with pytest.raises(ResourceUnsupported, match="expired"):
        compile_aws_ec2_pilot_launch(**{**pilot, "now": now})


@pytest.fixture
def worker_binding(pilot, native_instance):
    launch, instance = native_instance
    return launch, dict(
        fleet=description(launch), original_template=original_template(launch), now=pilot["now"],
        reservation={"OwnerId": "123456789012", "Instances": [instance]},
        membership={"FleetId": FLEET, "ActiveInstances": [{
            "InstanceId": instance["InstanceId"], "InstanceType": INSTANCE_TYPE,
        }]},
    )


@pytest.mark.parametrize("mutation", [
    {"NextToken": "next"},
    {"FleetId": "fleet-22222222-2222-2222-2222-222222222222"},
    {"ActiveInstances": []},
    {"ActiveInstances": [{"InstanceId": "i-" + "4" * 17, "InstanceType": INSTANCE_TYPE}]},
    {"ActiveInstances": [{"InstanceId": "i-" + "1" * 17, "InstanceType": INSTANCE_TYPE,
                          "SpotInstanceRequestId": "sir-foreign"}]},
])
def test_worker_binding_rejects_unowned_or_incomplete_membership(worker_binding, mutation):
    launch, facts = worker_binding
    facts["membership"].update(mutation)
    with pytest.raises(ResourceUnsupported):
        launch.bind_running_worker(**facts)


def test_worker_binding_requires_original_volume_and_interface_ids(worker_binding):
    launch, facts = worker_binding
    worker = launch.bind_running_worker(**facts)
    assert (worker.instance_id, worker.volume_id, worker.interface_id) == (
        "i-" + "1" * 17, "vol-" + "2" * 17, "eni-" + "3" * 17,
    )
    interface = facts["reservation"]["Instances"][0]["NetworkInterfaces"][0]
    interface["Ipv6Addresses"] = [{"Ipv6Address": "2001:db8::1"}]
    with pytest.raises(ResourceUnsupported, match="attachment IDs differ"):
        launch.bind_running_worker(**facts)
    interface.pop("Ipv6Addresses")
    facts["reservation"]["Instances"][0]["BlockDeviceMappings"][0]["Ebs"].pop("VolumeId")
    with pytest.raises(ResourceUnsupported, match="attachment IDs differ"):
        launch.bind_running_worker(**facts)


def test_management_confirmation_binds_original_private_worker_and_deadline(worker_binding):
    launch, facts = worker_binding
    worker = launch.bind_running_worker(**facts)
    online = {"InstanceId": worker.instance_id, "PlatformType": "Linux",
              "ResourceType": "EC2Instance", "PingStatus": "Online"}
    result = {"InstanceInformationList": [online]}
    worker.require_online_management_node(result, now=facts["now"])
    for change in (
        {"InstanceId": "i-" + "4" * 17}, {"PingStatus": "ConnectionLost"},
        {"ResourceType": "ManagedInstance"}, {"PlatformType": "Windows"},
    ):
        with pytest.raises(ResourceUnsupported, match="management node"):
            worker.require_online_management_node(
                {"InstanceInformationList": [online | change]}, now=facts["now"])
    with pytest.raises(ResourceUnsupported, match="management node"):
        worker.require_online_management_node(result, now=worker.deadline)


def test_retirement_requires_original_terminated_instance_and_both_attachments_absent(worker_binding):
    launch, facts = worker_binding
    worker = launch.bind_running_worker(**facts)
    instance = facts["reservation"]["Instances"][0] | {"State": {"Name": "terminated"}}
    reservations = {"Reservations": [facts["reservation"] | {"Instances": [instance]}]}
    retired = dict(instances=reservations, volumes={"Volumes": []}, interfaces={"NetworkInterfaces": []})
    worker.require_retired(**retired)
    for change in (
        {"instances": {"Reservations": []}},
        {"instances": {"Reservations": [facts["reservation"]]}},
        {"instances": {"Reservations": [{"OwnerId": "999999999999", "Instances": [instance]}]}},
        {"volumes": {"Volumes": [{"VolumeId": worker.volume_id}]}},
        {"interfaces": {"NetworkInterfaces": [{"NetworkInterfaceId": worker.interface_id}]}},
        {"interfaces": {"NetworkInterfaces": [], "NextToken": "next"}},
    ):
        with pytest.raises(ResourceOutcomeUnknown, match="retirement is unconfirmed"):
            worker.require_retired(**(retired | change))


def test_native_management_and_retirement_requests_target_only_bound_ids(worker_binding):
    launch, facts = worker_binding
    worker = launch.bind_running_worker(**facts)
    session = pytest.importorskip("botocore.session").get_session()
    factory = pytest.importorskip("botocore.serialize").create_serializer
    ec2 = session.get_service_model("ec2")
    effective = {
        action: factory(ec2.metadata["protocol"]).serialize_to_request(params, ec2.operation_model(action))["body"]
        for action, params in worker.retirement_lookup_parameters().items()
    }
    assert effective["DescribeInstances"]["InstanceId.1"] == worker.instance_id
    assert effective["DescribeVolumes"]["Filter.1.Name"] == "volume-id"
    assert effective["DescribeVolumes"]["Filter.1.Value.1"] == worker.volume_id
    assert effective["DescribeNetworkInterfaces"]["Filter.1.Name"] == "network-interface-id"
    assert effective["DescribeNetworkInterfaces"]["Filter.1.Value.1"] == worker.interface_id
    ssm = session.get_service_model("ssm")
    request = factory(ssm.metadata["protocol"]).serialize_to_request(
        worker.management_node_parameters(), ssm.operation_model("DescribeInstanceInformation")
    )
    assert "InstanceIds" in request["body"].decode()
    assert worker.instance_id in request["body"].decode()
