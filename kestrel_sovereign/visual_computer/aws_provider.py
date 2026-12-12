"""Opt-in AWS visual provider for one original EC2 lease and its SSM channels."""

import asyncio
from contextlib import AsyncExitStack, ExitStack, contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import hmac
from pathlib import Path
import secrets
import socket

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import SecretStr
from kestrel_sdk.computer_use import DriverConnection, EnvironmentCapabilities, EnvironmentQuote, SessionRequest
from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown, ResourceUnsupported

from kestrel_sovereign._async_ownership import await_owned_operation, raise_owned_outcome, run_blocking_operation
from kestrel_sovereign.execution_custody import execution_terminal_error
from .aws_ec2_fleet import AwsEc2Fleet, EC2_ENDPOINT, one
from .aws_ec2_launch import (
    AwsEc2PilotProfile, AwsEc2PilotRates, PILOT_OPERATIONS, PROVIDER, REGION,
    RETIREMENT_RESERVE, compile_aws_ec2_pilot_launch, pilot_limits,
)
from .aws_guest import GuestBrokerCertificates
from .aws_guest_entry import GuestEnrollment
from .aws_ssm import AwsSsmTlsLane, AwsSsmWorkerEnrollment, SSM_ENDPOINT
from .aws_ssm_custody import AwsSsmLeaseLifecycle
from .aws_ssm_plugin import AwsSsmPlugin
from .local_worker import _tls_material, _transport_types


AWS_DRIVER = "aws-ssm-browser-v1"
MIN_AWS_OPERATION_SECONDS = 240
STS_ENDPOINT = f"https://sts.{REGION}.amazonaws.com"


def _loopback_ports():
    with ExitStack() as stack:
        listeners = [stack.enter_context(socket.socket()) for _ in range(3)]
        for listener in listeners:
            listener.bind(("127.0.0.1", 0))
        return [listener.getsockname()[1] for listener in listeners]


class AwsEc2EnvironmentProvider:
    def __init__(self, *, profile, rates, signing_key, plugin, clients=None):
        if (type(profile) is not AwsEc2PilotProfile or type(rates) is not AwsEc2PilotRates
                or type(plugin) is not AwsSsmPlugin or type(signing_key) is not bytes or len(signing_key) != 32):
            raise ResourceUnsupported("explicit trusted AWS visual provider settings required")
        self.profile, self.rates, self.signing_key, self.plugin = profile, rates, signing_key, plugin
        self.runtime = self.driver = self.fleet = self.ssm = self._sts = None
        self._clients = clients
        self._scope = ContextVar("aws_visual_original_operation", default=None)
        self._client_lock = asyncio.Lock()
        self._connections = {}

    def _bind(self, runtime, driver):
        if self.runtime is not None:
            raise ResourceConflict("AWS visual provider is already bound")
        self.runtime, self.driver = runtime, driver

    @contextmanager
    def _operation(self, runtime, record, current):
        if (runtime is not self.runtime or self._scope.get() is not None
                or record.request.provider_id != PROVIDER or current is None):
            raise ResourceConflict("original Core AWS provider operation required")
        current()
        token = self._scope.set((record, current, asyncio.current_task()))
        try:
            yield
        finally:
            self._scope.reset(token)

    def _original(self, *, scope=None, lease=None):
        original = self._scope.get()
        if original is None or original[2] is not asyncio.current_task():
            raise ResourceConflict("original Core AWS provider operation required")
        record, current, _ = original
        current()
        if scope is not None and (scope != record.request.scope or lease != record.lease):
            raise ResourceConflict("original Core AWS lease differs")
        return record, current

    def _make_clients(self):
        from botocore.config import Config
        from botocore.session import Session
        config = Config(retries={"total_max_attempts": 1, "mode": "standard"},
                        connect_timeout=4, read_timeout=6, proxies={})
        session = Session(profile=self.plugin.profile)
        return (session.create_client("ec2", region_name=REGION, endpoint_url=EC2_ENDPOINT, config=config),
                session.create_client("ssm", region_name=REGION, endpoint_url=SSM_ENDPOINT, config=config),
                session.create_client("sts", region_name=REGION, endpoint_url=STS_ENDPOINT, config=config))

    async def _initialize(self, current):
        from botocore.exceptions import BotoCoreError, ClientError

        async with self._client_lock:
            if self.fleet is not None:
                return
            current()
            try:
                ec2, ssm, sts = self._clients or await run_blocking_operation(self._make_clients)
            except (BotoCoreError, ClientError, OSError):
                raise ResourceOutcomeUnknown("original AWS client configuration is unavailable") from None
            if (sts.meta.service_model.service_name != "sts" or sts.meta.region_name != REGION
                    or sts.meta.endpoint_url != STS_ENDPOINT
                    or (sts.meta.config.retries or {}).get("total_max_attempts") != 1):
                raise ResourceConflict("original regional STS identity client required")
            fleet = AwsEc2Fleet(self.runtime.repository, ec2, clock=self.runtime._now)
            self.ssm = AwsSsmLeaseLifecycle(self.runtime.repository, ssm, plugin=self.plugin)
            self._sts = sts
            self.fleet = fleet

    async def _require_original_account(self, record, current):
        from botocore.exceptions import BotoCoreError, ClientError

        configured = self.profile.instance_profile_arn.split(":")[4]
        expected = record.aws_ec2.account_id if record.aws_ec2 is not None else configured
        if configured != expected:
            raise ResourceConflict("configured AWS account differs from original EC2 lease")
        current()
        try:
            identity = await run_blocking_operation(self._sts.get_caller_identity)
        except (BotoCoreError, ClientError, OSError):
            raise ResourceOutcomeUnknown("original AWS account is unconfirmed") from None
        current()
        if identity.get("Account") != expected:
            raise ResourceConflict("current AWS identity differs from original EC2 lease account")

    async def capabilities(self):
        return EnvironmentCapabilities(provider_id=PROVIDER, location="remote",
            surfaces=frozenset({"browser"}), operations=PILOT_OPERATIONS)

    async def quote(self, request):
        now = self.runtime._now() if self.runtime is not None else datetime.now(UTC)
        _, hourly, upper = pilot_limits(request, self.profile, self.rates,
            approved_until=request.expires_at + RETIREMENT_RESERVE, now=now)
        return EnvironmentQuote(quote_id=secrets.token_hex(16), request_id=request.request_id,
            request_sha256=request.digest(), scope=request.scope, provider_id=PROVIDER, location="remote",
            region=REGION, expires_at=min(request.expires_at, now + timedelta(minutes=2)),
            hourly_cost_usd=hourly, estimated_total_cost_usd=upper, capabilities=await self.capabilities())

    def _signer(self, request):
        return Ed25519PrivateKey.from_private_bytes(hmac.digest(
            self.signing_key, b"kestrel-ec2-guest-signer-v1\x00" + request.digest().encode("ascii"), "sha256"))

    async def acquire(self, request, quote):
        record, current = self._original()
        if record.request != request or record.quote != quote or record.phase not in {"quoted", "acquiring"}:
            raise ResourceConflict("original Core AWS launch admission differs")
        if record.aws_ec2 is not None and record.aws_ec2.stage not in {"template_ready", "fleet_ready"}:
            raise ResourceOutcomeUnknown("original EC2 acquisition may have dispatched; no create replay")
        _transport_types()
        await run_blocking_operation(self.plugin.require_executable)
        await self._initialize(current)
        await self._require_original_account(record, current)
        profile = self.profile
        plan = compile_aws_ec2_pilot_launch(request, quote, profile, self.rates,
            described_ami=one(await self.fleet.call("describe_images", current, ImageIds=[profile.ami_id]), "Images"),
            described_subnet=one(await self.fleet.call("describe_subnets", current, SubnetIds=[profile.subnet_id]), "Subnets"),
            described_security_group=one(await self.fleet.call("describe_security_groups", current,
                GroupIds=[profile.security_group_id]), "SecurityGroups"),
            enrollment_public_key=self._signer(request).public_key().public_bytes_raw(),
            approved_until=request.expires_at + RETIREMENT_RESERVE, now=self.runtime._now())
        return await self.fleet.acquire(record, plan, current=current)

    async def connect(self, scope, lease):
        record, current = self._original(scope=scope, lease=lease)
        owner = self._connections.get(record.session_id)
        if owner is not None and owner.enrollment is not None:
            return owner.connection
        state = record.aws_ec2
        if (state is None or state.stage != "worker_ready" or record.phase != "leased"
                or record.aws_ssm is not None or owner is not None):
            raise ResourceOutcomeUnknown("original EC2 guest setup requires reconciliation")
        await self._initialize(current)
        await self._require_original_account(record, current)
        worker = state.worker
        await self.fleet.wait_for_initialized_root(worker, current=current, zone=self.profile.zone,
                                                   timeout=record.request.ready_timeout_seconds)
        online = await self._online(worker, current, record.request.ready_timeout_seconds)
        normal, priority, bootstrap = _loopback_ports()
        await self.ssm.prepare(record, worker, normal=normal, priority=priority, bootstrap=bootstrap, current=current)
        owner = AwsVisualConnection(record, lease)
        self._connections[record.session_id] = owner
        request = SessionRequest(session_id=record.session_id, scope=scope, lease_id=lease.lease_id,
            surface="browser", expires_at=lease.expires_at, required_capabilities=record.request.required_capabilities)
        ca, client_pin, certs, contexts = _tls_material(lease.expires_at)
        payload = GuestEnrollment(worker=worker, request=record.request, lease=lease, session=request,
            credential=owner.connection.credential, certificates=GuestBrokerCertificates(ca, client_pin, certs))
        await owner.streams.enter_async_context(self.ssm.open_guest(record, payload, self._signer(record.request), current=current))
        lanes = []
        for role in ("normal", "priority"):
            identity = await self.ssm.open_forward(record, role, current=current)
            lanes.append(AwsSsmTlsLane(identity, certs[role]["sha256"], contexts[role]))
        enrollment = AwsSsmWorkerEnrollment(worker, tuple(lanes), request=record.request, lease=lease,
                                              management_node=online, clock=self.runtime._now)
        await self.ssm.attach(record, enrollment, current=current)
        owner.enrollment = enrollment
        return owner.connection

    async def _online(self, worker, current, timeout):
        from botocore.exceptions import BotoCoreError, ClientError
        async with asyncio.timeout(timeout):
            while True:
                current()
                try:
                    result = await run_blocking_operation(
                        lambda: self.ssm._ssm.describe_instance_information(**worker.management_node_parameters()))
                except ClientError as error:
                    if error.response.get("Error", {}).get("Code") not in {"Throttling", "ThrottlingException"}:
                        raise ResourceOutcomeUnknown("original EC2 management status is unconfirmed") from None
                    await asyncio.sleep(1)
                    continue
                except (BotoCoreError, OSError):
                    raise ResourceOutcomeUnknown("original EC2 management status is unconfirmed") from None
                current()
                nodes = result.get("InstanceInformationList", [])
                if result.get("NextToken") or len(nodes) > 1 or (nodes and nodes[0].get("InstanceId") != worker.instance_id):
                    raise ResourceConflict("original EC2 management node differs")
                if nodes and nodes[0].get("PingStatus") == "Online":
                    worker.require_online_management_node(result, now=self.runtime._now())
                    return result
                await asyncio.sleep(1)

    async def inspect(self, scope, lease):
        record, _ = self._original(scope=scope, lease=lease)
        owner = self._connections.get(record.session_id)
        if owner is None or not owner.ready or owner.closing:
            raise ResourceOutcomeUnknown("original AWS browser readiness is not retained")
        return lease.model_copy(update={"state": "ready"})

    async def release(self, scope, lease):
        record, current = self._original(scope=scope, lease=lease)
        if record.phase != "releasing" or record.aws_ec2 is None:
            raise ResourceConflict("original Core AWS release intent required")
        await self._initialize(current)
        await self._require_original_account(record, current)
        owner = self._connections.get(record.session_id)
        if owner is not None and owner.enrollment is not None:
            owner.enrollment.begin_retirement()
        failures = []
        if owner is not None:
            owner.closing = True
            result = await await_owned_operation(owner.streams.aclose(), retain_originals=True,
                cancel_on_caller_cancellation=False, name="aws-guest-release")
            try:
                raise_owned_outcome(result, operation="original EC2 guest release")
            except BaseException as error:
                failures.append(error)
        if record.aws_ssm is not None and not record.aws_ssm.retired:
            for role in ("normal", "priority", "bootstrap"):
                if record.aws_ssm.lane(role).state == "starting":
                    continue  # Check this unknown lane after exact Fleet retirement.
                try:
                    await self.ssm.close(record, role, current=current)
                except BaseException as error:
                    failures.append(error)
        # EC2 termination must remain reachable even when SSM cleanup is
        # uncertain. The lease retains both receipts until each is proved.
        try:
            await self.fleet.close(record, current=current)
            if record.aws_ssm is not None and not record.aws_ssm.retired:
                await self.ssm.finish_after_fleet_retirement(record, current=current)
        except BaseException as error:
            failures.append(error)
        if failures:
            raise execution_terminal_error(*failures, retain_originals=True)
        return lease.model_copy(update={"state": "released", "released_at": self.runtime._now()})

    def _forget_released(self, record):
        if record.phase == "released" and record.aws_ec2 is not None and record.aws_ec2.stage == "retired":
            self._connections.pop(record.session_id, None)


class AwsVisualConnection:
    def __init__(self, record, lease):
        self.scope, self.lease = record.request.scope, lease
        self.streams = AsyncExitStack()
        self.enrollment = None
        self.ready = self.closing = False
        self.workspace_attempts = set()
        self.connection = DriverConnection(lease_id=lease.lease_id, driver_id=AWS_DRIVER,
            endpoint=SecretStr(f"aws-ssm:{lease.lease_id}"), credential=SecretStr(secrets.token_hex(32)),
            expires_at=lease.expires_at)


def environment_provider_factory(*, settings):
    if set(settings) != {"profile", "rates", "signing_key", "session_manager"}:
        raise ResourceUnsupported("explicit trusted AWS visual provider settings required")
    rates = dict(settings["rates"])
    if isinstance(rates["valid_until"], str):
        rates["valid_until"] = datetime.fromisoformat(rates["valid_until"])
    for name in ("compute_hourly_usd", "ipv4_hourly_usd", "storage_gib_month_usd", "initialization_usd_per_gib",
                 "other_allowance_usd"):
        rates[name] = Decimal(str(rates[name]))
    plugin = dict(settings["session_manager"])
    plugin["executable"] = Path(plugin["executable"])
    return AwsEc2EnvironmentProvider(profile=AwsEc2PilotProfile(**settings["profile"]),
        rates=AwsEc2PilotRates(**rates), signing_key=settings["signing_key"], plugin=AwsSsmPlugin(**plugin))
