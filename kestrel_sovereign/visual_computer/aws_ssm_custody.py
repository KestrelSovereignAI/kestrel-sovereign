"""SSM session identities and transitions on the original Core lease row."""

from collections.abc import Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator
from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown

from kestrel_sovereign._async_ownership import run_blocking_operation
from kestrel_sovereign.execution_custody import execution_terminal_error
from .aws_ec2_launch import AwsEc2PilotWorker
from .aws_guest_channel import enrolled_guest
from .aws_ssm import (
    REGION, SSM_ENDPOINT, AwsSsmForward, AwsSsmSessionIdentity, AwsSsmStartedForward,
    AwsSsmWorkerEnrollment, SsmRole,
)
from .aws_ssm_plugin import AwsSsmPlugin, AwsSsmPluginProcess


class AwsSsmLaneState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    local_port: int
    state: Literal["planned", "starting", "declined", "open", "closing", "closed"] = "planned"
    session_id: str | None = None


class AwsSsmLeaseState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, revalidate_instances="always")
    worker: AwsEc2PilotWorker
    lease_id: str
    normal: AwsSsmLaneState
    priority: AwsSsmLaneState
    bootstrap: AwsSsmLaneState | None = None
    retired: bool = False

    @model_validator(mode="after")
    def require_valid(self):
        lanes = self._lanes()
        if len({lane.local_port for lane in lanes.values()}) != len(lanes):
            raise ValueError("original SSM lanes require distinct ports")
        session_ids = [lane.session_id for lane in lanes.values() if lane.session_id is not None]
        if len(set(session_ids)) != len(session_ids):
            raise ValueError("original SSM lanes require distinct native identities")
        for role, lane in lanes.items():
            plan = AwsSsmForward(self.worker, role, lane.local_port)
            if lane.session_id is not None:
                AwsSsmSessionIdentity(plan, lane.session_id)
            if ((lane.state in {"planned", "starting", "declined"} and lane.session_id is not None)
                    or (lane.state in {"open", "closing"} and lane.session_id is None)):
                raise ValueError("SSM lane state does not match its native identity")
        if self.retired and any(lane.state != "closed" for lane in lanes.values()):
            raise ValueError("SSM retirement requires original lanes closed")
        return self

    def _lanes(self):
        lanes = {"normal": self.normal, "priority": self.priority}
        if self.bootstrap is not None:
            lanes["bootstrap"] = self.bootstrap
        return lanes

    def lane(self, role: SsmRole):
        try:
            return self._lanes()[role]
        except KeyError:
            raise ResourceConflict("original SSM lane was never planned") from None

    def require_lease(self, record):
        if (record.lease is None or record.lease.lease_id != self.lease_id
                or record.quote is None or record.lease.quote_id != record.quote.quote_id):
            raise ResourceConflict("original SSM lease is absent or differs")
        self.worker.require_original_lease(record.request, record.lease)

    def require_successor(self, previous, *, releasing, fleet_retired=False):
        lanes = self._lanes()
        if previous is None:
            if releasing or self.retired or any(lane.state != "planned" for lane in lanes.values()):
                raise ResourceConflict("original SSM custody requires a launch plan")
            return
        if self.worker != previous.worker or self.lease_id != previous.lease_id or previous.retired:
            raise ResourceConflict("original SSM worker custody differs")
        original = previous._lanes()
        if original.keys() != lanes.keys():
            raise ResourceConflict("original SSM lane plan differs")
        pairs = [(original[role], lane) for role, lane in lanes.items() if original[role] != lane]
        if self.retired:
            if not releasing or pairs:
                raise ResourceConflict("SSM retirement must preserve original lane receipts")
            return
        if len(pairs) != 1:
            raise ResourceConflict("one original SSM lane transition required")
        old, new = pairs[0]
        allowed = {("planned", "closed"), ("declined", "closed"), ("open", "closing"), ("closing", "closed")} if releasing else {
            ("planned", "starting"), ("starting", "open"), ("starting", "declined"),
        }
        if releasing and fleet_retired:
            allowed.add(("starting", "closed"))
        if (old.local_port != new.local_port or (old.state, new.state) not in allowed
                or (old.state != "starting" and old.session_id != new.session_id)):
            raise ResourceConflict("original SSM lane transition differs or is already issued")

    def advance(self, role: SsmRole, *, state, session_id=None):
        lane = self.lane(role)
        value = AwsSsmLaneState(local_port=lane.local_port, state=state,
                               session_id=lane.session_id if session_id is None else session_id)
        return self.model_copy(update={role: value})


class AwsSsmLeaseLifecycle:
    """Dispatch exact AWS operations only after committing their lease intent."""

    def __init__(self, repository, ssm, *, plugin: AwsSsmPlugin | None = None):
        if (ssm.meta.service_model.service_name != "ssm" or ssm.meta.region_name != REGION
                or ssm.meta.endpoint_url != SSM_ENDPOINT
                or (ssm.meta.config.retries or {}).get("total_max_attempts") != 1):
            raise ResourceConflict("original regional SSM client with a single attempt required")
        self._repository, self._ssm = repository, ssm
        if plugin is not None and type(plugin) is not AwsSsmPlugin:
            raise ResourceConflict("original native Session Manager plugin required")
        self._plugin = plugin
        self._plugins = {}
        self._enrollments = {}

    async def prepare(self, record, worker: AwsEc2PilotWorker, *, normal: int, priority: int,
                      current, bootstrap: int | None = None):
        if record.lease is None:
            raise ResourceConflict("original EC2 lease is required before SSM")
        plan = AwsSsmLeaseState(worker=worker, lease_id=record.lease.lease_id,
            normal=AwsSsmLaneState(local_port=normal), priority=AwsSsmLaneState(local_port=priority),
            bootstrap=AwsSsmLaneState(local_port=bootstrap) if bootstrap is not None else None)
        await self._repository.advance_aws_ssm(record.request.scope, record, plan, guard=current)

    async def start(self, record, role: SsmRole, *, current) -> AwsSsmStartedForward:
        from botocore.exceptions import BotoCoreError, ClientError
        current()
        state = self._state(record)
        if datetime.now(UTC) >= record.lease.expires_at:
            raise ResourceConflict("original SSM lease is expired")
        lane = state.lane(role)
        if lane.state != "planned":
            raise ResourceConflict("original SSM start was already issued")
        plan = AwsSsmForward(state.worker, role, lane.local_port)
        await self._repository.advance_aws_ssm(
            record.request.scope, record, state.advance(role, state="starting"), guard=current,
        )
        current()
        try:
            response = await run_blocking_operation(lambda: self._ssm.start_session(**plan.start_parameters()))
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code")
            status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
            if code in {"AccessDenied", "AccessDeniedException", "TargetNotConnected"} and 400 <= status < 500:
                await self._repository.advance_aws_ssm(record.request.scope, record,
                    record.aws_ssm.advance(role, state="declined"), guard=current)
                raise ResourceOutcomeUnknown("original SSM start was declined") from None
            raise ResourceOutcomeUnknown("original SSM start acknowledgement is unconfirmed") from None
        except (BotoCoreError, OSError):
            raise ResourceOutcomeUnknown("original SSM start acknowledgement is unconfirmed") from None
        forward = plan.accept_start(response)
        await self._repository.advance_aws_ssm(record.request.scope, record,
            record.aws_ssm.advance(role, state="open", session_id=forward.identity.session_id), guard=current)
        return forward

    async def open_forward(self, record, role: SsmRole, *, current):
        """Activate the original native plugin only after its SSM ID is durable."""
        if self._plugin is None:
            raise ResourceConflict("native Session Manager plugin is unconfigured")
        await run_blocking_operation(self._plugin.require_executable)
        forward = await self.start(record, role, current=current)
        plugin = AwsSsmPluginProcess(self._plugin, forward)
        self._plugins[self._key(record), role] = plugin
        await plugin.open(current)
        return forward.identity

    @asynccontextmanager
    async def open_guest(self, record, enrollment, signer, *, current):
        state = self._state(record)
        if (enrollment.request != record.request or enrollment.lease != record.lease
                or enrollment.session.session_id != record.session_id or enrollment.worker != state.worker):
            raise ResourceConflict("original guest enrollment differs from Core lease custody")
        identity = await self.open_forward(record, "bootstrap", current=current)
        async with enrolled_guest(identity, enrollment, signer, current=current):
            yield

    async def attach(self, record, enrollment: AwsSsmWorkerEnrollment, *, current):
        """Bind live mTLS operations to the independently durable SSM IDs."""
        original = await self._repository.get(
            record.request.scope, session_id=record.session_id, guard=current,
        )
        if original != record:
            raise ResourceConflict("original SSM lease changed before attachment")
        state = self._state(original)
        key = self._key(record)
        if (type(enrollment) is not AwsSsmWorkerEnrollment or key in self._enrollments
                or state.normal.state != "open" or state.priority.state != "open"):
            raise ResourceConflict("original SSM lanes are unavailable for attachment")
        forwards = {}
        for role in ("normal", "priority"):
            lane = getattr(state, role)
            forwards[role] = AwsSsmSessionIdentity(AwsSsmForward(state.worker, role, lane.local_port), lane.session_id)
        enrollment.require_owner(state.worker, record.lease, forwards)
        self._enrollments[key] = enrollment

    async def close(self, record, role: SsmRole, *, current):
        from botocore.exceptions import BotoCoreError, ClientError
        current()
        state = self._state(record)
        lane = state.lane(role)
        if record.phase != "releasing":
            raise ResourceConflict("original EC2 lease release intent is required before SSM close")
        enrollment = self._enrollments.get(self._key(record))
        if enrollment is not None:
            enrollment.begin_retirement()
            enrollment.require_drained()
        if lane.state == "closed":
            return
        if lane.state == "starting":
            raise ResourceOutcomeUnknown("original SSM start outcome needs reconciliation")
        if lane.state in {"planned", "declined"}:
            await self._repository.advance_aws_ssm(record.request.scope, record,
                state.advance(role, state="closed"), guard=current)
            return
        original = AwsSsmSessionIdentity(AwsSsmForward(state.worker, role, lane.local_port), lane.session_id)
        try:
            if lane.state == "open":
                await self._repository.advance_aws_ssm(record.request.scope, record,
                    state.advance(role, state="closing"), guard=current)
                current()
                try:
                    receipt = await run_blocking_operation(
                        lambda: self._ssm.terminate_session(**original.termination_parameters()))
                except (BotoCoreError, ClientError, OSError):
                    raise ResourceOutcomeUnknown("original SSM termination acknowledgement is unconfirmed") from None
                if receipt.get("SessionId") != original.session_id:
                    raise ResourceOutcomeUnknown("original SSM termination acknowledgement differs")
        except BaseException as failure:
            try:
                await self._stop_plugin(record, role)
            except BaseException as retirement:
                raise execution_terminal_error(failure, retirement, retain_originals=True)
            raise
        await self._stop_plugin(record, role)
        await self._require_history(original, current)
        await self._repository.advance_aws_ssm(record.request.scope, record,
            record.aws_ssm.advance(role, state="closed"), guard=current)

    async def _require_history(self, original, current, *, worker_retired=False):
        from botocore.exceptions import BotoCoreError, ClientError
        current()
        try:
            history = await run_blocking_operation(lambda: self._ssm.describe_sessions(**original.history_parameters()))
        except (BotoCoreError, ClientError, OSError):
            raise ResourceOutcomeUnknown("original SSM termination history is unconfirmed") from None
        current()
        original.require_history_termination(history, worker_retired=worker_retired)

    async def _stop_plugin(self, record, role):
        key = self._key(record), role
        plugin = self._plugins.get(key)
        if plugin is not None:
            await plugin.stop()
            if self._plugins.get(key) is plugin:
                self._plugins.pop(key)

    async def finish(self, record, *, instances: Mapping, volumes: Mapping, interfaces: Mapping, current):
        state = self._state(record)
        state.worker.require_retired(instances=instances, volumes=volumes, interfaces=interfaces)
        await self._finish(record, state, current)

    async def finish_after_fleet_retirement(self, record, *, current):
        from botocore.exceptions import BotoCoreError, ClientError
        fleet = record.aws_ec2
        if fleet is None or fleet.stage != "retired":
            raise ResourceConflict("original EC2 Fleet retirement receipt is required")
        fleet.require_record(record)
        state = self._state(record)
        pending = [(role, lane) for role, lane in state._lanes().items() if lane.state in {"starting", "closing"}]
        if pending:
            current()
            try:
                active = await run_blocking_operation(lambda: self._ssm.describe_sessions(
                    State="Active", Filters=[{"key": "Target", "value": state.worker.instance_id}]))
            except (BotoCoreError, ClientError, OSError):
                raise ResourceOutcomeUnknown("original SSM active sessions are unconfirmed") from None
            if active.get("NextToken") or active.get("Sessions") != []:
                raise ResourceOutcomeUnknown("original retired EC2 worker still has active SSM sessions")
            for role, lane in pending:
                if lane.state == "closing":
                    # SSM can retain Terminating history after the exact
                    # worker is gone and the active-session query is empty.
                    await self._stop_plugin(record, role)
                    original = AwsSsmSessionIdentity(AwsSsmForward(state.worker, role, lane.local_port), lane.session_id)
                    await self._require_history(original, current, worker_retired=True)
                await self._repository.advance_aws_ssm(record.request.scope, record,
                    record.aws_ssm.advance(role, state="closed"), guard=current)
        await self._finish(record, self._state(record), current)

    async def _finish(self, record, state, current):
        current()
        key = self._key(record)
        enrollment = self._enrollments.get(key)
        if enrollment is not None:
            enrollment.require_drained()
        await self._repository.advance_aws_ssm(record.request.scope, record,
            state.model_copy(update={"retired": True}), guard=current)
        self._enrollments.pop(key, None)

    @staticmethod
    def _key(record):
        return record.request.scope, record.session_id, record.lease.lease_id

    @staticmethod
    def _state(record):
        if record.aws_ssm is None:
            raise ResourceConflict("original SSM lease custody is absent")
        record.aws_ssm.require_lease(record)
        return record.aws_ssm
