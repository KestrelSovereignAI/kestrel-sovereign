"""Private SSM port and mTLS bindings for one original EC2 browser worker."""

from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import re
import ssl
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import SecretStr
from kestrel_sdk.computer_use import ComputerSession, EnvironmentLease, EnvironmentRequest, SessionRequest
from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown, ResourceUnsupported

from .aws_ec2_launch import ENROLLMENT_PORT, REGION, AwsEc2PilotWorker
from .docker import _json, _record
from .local_worker import _transport_types
from .worker_broker import LaneRole
from .worker_profile import DRIVER


Lane = Literal["normal", "priority"]
SsmRole = Literal["normal", "priority", "bootstrap"]
SSM_DOCUMENT = "AWS-StartPortForwardingSession"
SSM_ENDPOINT = f"https://ssm.{REGION}.amazonaws.com"
STREAM_HOST = f"ssmmessages.{REGION}.amazonaws.com"
PLUGIN_RESPONSE_ENV = "AWS_SSM_START_SESSION_RESPONSE"
_SESSION_ID = re.compile(r"[A-Za-z0-9_+=,.@-]{1,96}", re.ASCII)
# AWS sends an opaque Base64 routing value despite the field name.
_CELL_STREAM = re.compile(
    r"role=publish_subscribe&cell-number=(?=.{4,512}$)"
    r"(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?",
    re.ASCII,
)
# AWS returns opaque tokens longer than the length in its public API model.
_MAX_START_TOKEN_LENGTH = 4096


@dataclass(frozen=True)
class AwsSsmForward:
    """An SSM port-forward plan with a fixed guest loopback destination."""

    worker: AwsEc2PilotWorker
    lane: SsmRole
    local_port: int

    def __post_init__(self):
        if (type(self.worker) is not AwsEc2PilotWorker or self.lane not in ("normal", "priority", "bootstrap")
                or type(self.local_port) is not int or not 1024 <= self.local_port <= 65535):
            raise ResourceUnsupported("invalid private SSM worker port plan")

    def start_parameters(self) -> dict:
        return {
            "Target": self.worker.instance_id,
            "DocumentName": SSM_DOCUMENT,
            "Parameters": {
                "portNumber": [str(ENROLLMENT_PORT if self.lane == "bootstrap" else LaneRole(self.lane).port)],
                "localPortNumber": [str(self.local_port)],
            },
        }

    def accept_start(self, response: Mapping) -> "AwsSsmStartedForward":
        """Validate fields from the original authenticated StartSession call."""
        session_id = response.get("SessionId")
        url = response.get("StreamUrl")
        token = response.get("TokenValue")
        if (type(session_id) is not str or not _SESSION_ID.fullmatch(session_id)
                or type(url) is not str or type(token) is not str or not 0 < len(token) <= _MAX_START_TOKEN_LENGTH
                or not token.isascii() or any(ord(char) < 33 or ord(char) > 126 for char in token)):
            raise ResourceOutcomeUnknown("original SSM start response is incomplete")
        try:
            stream = urlsplit(url)
        except ValueError:
            stream = None
        if (stream is None or not url.isascii() or any(ord(char) <= 32 or ord(char) >= 127 for char in url)
                or stream.scheme != "wss" or stream.netloc != STREAM_HOST
                or stream.path != f"/v1/data-channel/{session_id}" or stream.fragment
                or (stream.query not in {"stream=input", "stream=output", "role=publish_subscribe"}
                    and not _CELL_STREAM.fullmatch(stream.query))):
            raise ResourceOutcomeUnknown("original SSM stream does not match the region and session")
        return AwsSsmStartedForward(AwsSsmSessionIdentity(self, session_id), url, SecretStr(token))


@dataclass(frozen=True)
class AwsSsmSessionIdentity:
    """Original non-secret SSM facts needed to close and reconcile a tunnel."""

    plan: AwsSsmForward
    session_id: str

    def __post_init__(self):
        if (type(self.plan) is not AwsSsmForward or type(self.session_id) is not str
                or not _SESSION_ID.fullmatch(self.session_id)):
            raise ResourceUnsupported("invalid original SSM session identity")

    def require_history_termination(self, response: Mapping, *, worker_retired=False) -> None:
        """Accept terminal history for the original target and session ID."""
        sessions = response.get("Sessions", ())
        closed_statuses = {"Terminated", "Terminating"} if worker_retired else {"Terminated"}
        if (response.get("NextToken") or len(sessions) != 1
                or sessions[0].get("SessionId") != self.session_id
                or sessions[0].get("Target") != self.plan.worker.instance_id
                or sessions[0].get("DocumentName") != SSM_DOCUMENT
                or sessions[0].get("Status") not in closed_statuses):
            raise ResourceOutcomeUnknown("original SSM tunnel retirement is unconfirmed")

    def termination_parameters(self) -> dict:
        return {"SessionId": self.session_id}

    def history_parameters(self) -> dict:
        return {"State": "History", "Filters": [{"key": "SessionId", "value": self.session_id}]}


@dataclass(frozen=True)
class AwsSsmStartedForward:
    identity: AwsSsmSessionIdentity
    stream_url: str = field(repr=False)
    token: SecretStr = field(repr=False)

    def plugin_invocation(self, executable: Path, *, profile: str) -> tuple[tuple[str, ...], dict[str, str]]:
        """Use the modern AWS plugin's child-only environment for the response."""
        if not executable.is_absolute():
            raise ResourceUnsupported("trusted absolute Session Manager plugin path required")
        request = self.identity.plan.start_parameters()
        response = json.dumps({
            "SessionId": self.identity.session_id,
            "StreamUrl": self.stream_url,
            "TokenValue": self.token.get_secret_value(),
        }, separators=(",", ":"))
        return (
            (str(executable), PLUGIN_RESPONSE_ENV, REGION, "StartSession", profile,
             json.dumps(request, separators=(",", ":")), SSM_ENDPOINT),
            {PLUGIN_RESPONSE_ENV: response},
        )


@dataclass(frozen=True)
class AwsSsmTlsLane:
    forward: AwsSsmSessionIdentity
    certificate_sha256: str = field(repr=False)
    client_context: ssl.SSLContext = field(repr=False)


class AwsSsmWorkerEnrollment:
    """Host-side pinned lanes and the exact SSM cleanup identities.

    The caller owns AWS dispatch, guest bootstrap and durable Core custody.
    """

    def __init__(self, worker: AwsEc2PilotWorker, lanes: tuple[AwsSsmTlsLane, AwsSsmTlsLane],
                 *, request: EnvironmentRequest, lease: EnvironmentLease, management_node: Mapping, clock):
        now = clock()
        worker.require_original_lease(request, lease)
        if (now.utcoffset() is None or lease.state not in {"pending", "ready"} or now >= lease.expires_at):
            raise ResourceConflict("private SSM worker does not match the original environment lease")
        worker.require_online_management_node(management_node, now=now)
        by_role = {lane.forward.plan.lane: lane for lane in lanes}
        if (len(lanes) != 2 or set(by_role) != {"normal", "priority"}
                or any(lane.forward.plan.worker != worker for lane in lanes)
                or len({lane.forward.session_id for lane in lanes}) != 2
                or len({lane.forward.plan.local_port for lane in lanes}) != 2
                or len({lane.certificate_sha256 for lane in lanes}) != 2):
            raise ResourceConflict("private SSM worker lanes differ from original EC2 custody")
        target, transport = _transport_types()
        self._worker = worker
        self._lease = lease
        self._forwards = {role: lane.forward for role, lane in by_role.items()}
        self._transports = {
            role: transport(target(
                address="127.0.0.1", port=lane.forward.plan.local_port,
                server_name=f"{role}.worker.kestrel.invalid",
                certificate_sha256=lane.certificate_sha256, expires_at=lease.expires_at,
            ), lane.client_context, clock=clock)
            for role, lane in by_role.items()
        }
        self._fenced = False
        self._inflight = 0

    async def exchange(self, lane: Lane, request: bytes, *, admission) -> bytes:
        if lane not in self._transports:
            raise ResourceUnsupported("unknown private SSM worker lane")
        if self._fenced:
            raise ResourceConflict("private SSM worker enrollment is fenced")

        @asynccontextmanager
        async def fenced_admission():
            async with admission as current:
                def check():
                    if self._fenced:
                        raise ResourceConflict("private SSM worker enrollment is fenced")
                    return current()

                yield check

        self._inflight += 1
        try:
            return await self._transports[lane].exchange(request, admission=fenced_admission())
        finally:
            self._inflight -= 1

    async def verify_browser(self, request: SessionRequest, *, credential: SecretStr, admission) -> ComputerSession:
        """Confirm both pinned lanes reach the original ready SDK session."""
        if (request.scope != self._lease.scope or request.lease_id != self._lease.lease_id
                or request.surface != "browser" or request.expires_at > self._lease.expires_at):
            raise ResourceConflict("private SSM browser request differs from the original lease")
        if type(credential) is not SecretStr or not credential.get_secret_value():
            raise ResourceUnsupported("original browser credential required")
        sessions = []
        for lane in ("normal", "priority"):
            request_id = uuid4().hex
            raw = _json({
                "schema_version": 1, "id": request_id, "operation": "status",
                "secret": credential.get_secret_value(),
                "arguments": {"session_id": request.session_id, "scope": request.scope.model_dump(mode="json")},
            }) + b"\n"
            reply = await self.exchange(lane, raw, admission=admission())
            try:
                payload = json.loads(reply)
                if set(payload) != {"schema_version", "id", "result"} or payload["schema_version"] != 1 or payload["id"] != request_id:
                    raise ValueError
            except (ValueError, TypeError, KeyError, UnicodeError):
                raise ResourceOutcomeUnknown("original private SSM browser readiness is unconfirmed") from None
            value = _record(ComputerSession, payload["result"])
            if (value.scope != request.scope or value.session_id != request.session_id
                    or value.lease_id != request.lease_id or value.driver_id != DRIVER or value.surface != request.surface
                    or value.state != "ready" or value.controller != "agent" or value.control_epoch != 0
                    or value.expires_at != request.expires_at or not request.required_capabilities <= value.capabilities):
                raise ResourceConflict("original private SSM browser session differs")
            sessions.append(value)
        if sessions[0] != sessions[1]:
            raise ResourceConflict("private SSM lanes returned different browser sessions")
        return sessions[0]

    def begin_retirement(self) -> tuple[AwsSsmSessionIdentity, AwsSsmSessionIdentity]:
        """Fence both lanes before returning the exact native teardown plans."""
        self._fenced = True
        return self._forwards["normal"], self._forwards["priority"]

    def require_owner(self, worker, lease, forwards) -> None:
        if (worker != self._worker or lease.scope != self._lease.scope
                or lease.lease_id != self._lease.lease_id or forwards != self._forwards):
            raise ResourceConflict("leased SSM transport differs from the original lanes")

    def require_drained(self) -> None:
        if not self._fenced:
            raise ResourceConflict("private SSM worker enrollment must be fenced first")
        if self._inflight:
            raise ResourceOutcomeUnknown("original private SSM work has not retired")

    def require_retired(self, *, normal: Mapping, priority: Mapping, instances: Mapping,
                        volumes: Mapping, interfaces: Mapping) -> None:
        self.require_drained()
        self._forwards["normal"].require_history_termination(normal)
        self._forwards["priority"].require_history_termination(priority)
        self._worker.require_retired(instances=instances, volumes=volumes, interfaces=interfaces)
