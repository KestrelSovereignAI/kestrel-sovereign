"""Registered browser driver over the original AWS SSM worker connection."""

import asyncio
import base64
from contextlib import asynccontextmanager
import json
from uuid import uuid4

from pydantic import SecretBytes, ValidationError
from kestrel_sdk.computer_use import ActionReceipt, ComputerSession, ScreenFrame, ScreenObservation
from kestrel_sdk.operator import OperatorAuthorizationError
from kestrel_sdk.resources import ResourceConflict, ResourceNotFound, ResourceOutcomeUnknown, ResourceUnsupported

from kestrel_sovereign._async_ownership import await_owned_operation
from .aws_provider import AWS_DRIVER
from .dispatch import native_dispatch, native_trace, raise_driver_borrow_outcome
from .docker import _json, _record
from .worker_profile import DRIVER, MAX_REQUEST
from .workspace_client import WorkspaceTransferClient, workspace_transfer_id


class AwsSsmBrowserDriver:
    driver_id = AWS_DRIVER

    def __init__(self):
        self.provider = None

    async def open(self, request, connection):
        record, current = self.provider._original()
        owner = self._owner(record.session_id, request.scope)
        if (connection != owner.connection or request.session_id != record.session_id
                or request.lease_id != owner.lease.lease_id):
            raise ResourceConflict("original AWS browser connection differs")
        session = await owner.enrollment.verify_browser(request, credential=connection.credential,
            admission=lambda: self._current(owner, current))
        owner.ready = True
        return session.model_copy(update={"driver_id": AWS_DRIVER})

    def _owner(self, session_id, scope):
        owner = self.provider._connections.get(session_id)
        if owner is None or owner.scope != scope or owner.closing or owner.enrollment is None:
            raise ResourceNotFound("original AWS visual connection unavailable")
        return owner

    @asynccontextmanager
    async def _current(self, owner, current):
        def check():
            current()
            if owner.closing:
                raise ResourceConflict("original AWS browser connection is fenced")
        check()
        yield check
        check()

    def _borrow(self, scope, session_id, session=None):
        egress = self.provider.runtime.egress
        matches = [call for key, call in egress._calls.items()
                   if key[:4] == (scope.tenant_id, scope.principal_id, scope.agent_id, session_id)
                   and key[-1] == "session" and asyncio.current_task() in call.jobs
                   and (session is None or call.session == session)]
        if len(matches) != 1:
            raise OperatorAuthorizationError("original visual session borrow required")
        return matches[0].check

    @staticmethod
    def _wire(session):
        if session.driver_id != AWS_DRIVER:
            raise ResourceConflict("original AWS browser driver differs")
        return session.model_copy(update={"driver_id": DRIVER}).model_dump(mode="json")

    @staticmethod
    def _session(value):
        original = _record(ComputerSession, value)
        if original.driver_id != DRIVER:
            raise ResourceConflict("original private browser driver differs")
        return original.model_copy(update={"driver_id": AWS_DRIVER})

    async def _rpc(self, owner, operation, arguments, current, *, priority=False):
        current()
        identifier = uuid4().hex
        raw = _json({"schema_version": 1, "id": identifier, "operation": operation,
                     "secret": owner.connection.credential.get_secret_value(), "arguments": arguments}) + b"\n"
        if len(raw) > MAX_REQUEST:
            raise ResourceUnsupported("original AWS worker request limit")
        trace = native_trace()
        if operation == "act" and trace is not None:
            trace.input_started = trace.rpc_started = True
        reply = await owner.enrollment.exchange("priority" if priority else "normal", raw,
                                                admission=self._current(owner, current))
        current()
        try:
            value = json.loads(reply)
            if type(value) is not dict or value.get("id") != identifier or value.get("schema_version") != 1:
                raise ValueError
        except (ValueError, TypeError, UnicodeError):
            raise ResourceOutcomeUnknown("invalid private AWS worker response") from None
        if "error" in value:
            reason = value["error"]
            if reason in ("stale_control", "stale_observation", "action_conflict", "control_conflict",
                          "control_pending", "workspace_conflict"):
                raise ResourceConflict(reason)
            if reason == "workspace_unavailable":
                raise ResourceNotFound(reason)
            if reason in ("unsupported_request", "unsupported_action", "unsupported_control", "workspace_unsupported"):
                raise ResourceUnsupported(reason)
            raise ResourceOutcomeUnknown("original AWS worker operation is unconfirmed")
        if set(value) != {"schema_version", "id", "result"}:
            raise ResourceOutcomeUnknown("original AWS worker result absent")
        return value["result"]

    async def _session_rpc(self, session, name, *, priority=False, **arguments):
        owner = self._owner(session.session_id, session.scope)
        if owner.lease.lease_id != session.lease_id or not owner.ready:
            raise ResourceConflict("original AWS browser lease differs")
        current = self._borrow(session.scope, session.session_id, session)
        return await self._rpc(owner, name, {"session": self._wire(session), **arguments}, current,
                               priority=priority)

    async def status(self, scope, session_id):
        owner = self._owner(session_id, scope)
        value = await self._rpc(owner, "status", {"session_id": session_id, "scope": scope.model_dump(mode="json")},
                                self._borrow(scope, session_id), priority=True)
        return self._session(value)

    async def observe(self, session):
        requested_at = self.provider.runtime._now()
        value = await self._session_rpc(session, "observe")
        try:
            observation = ScreenObservation(frame=_record(ScreenFrame, value["frame"]),
                image=SecretBytes(base64.b64decode(value["image_base64"], validate=True)))
        except (KeyError, ValueError, TypeError, ValidationError):
            raise ResourceOutcomeUnknown("invalid AWS worker observation") from None
        frame = observation.frame
        if frame.observed_at >= session.expires_at:
            raise ResourceConflict("AWS worker observation was captured after the lease expired")
        # An authenticated capture happens after dispatch. Its original guest
        # timestamp and the host dispatch time provide a conservative age.
        frame = frame.model_copy(update={"observed_at": min(frame.observed_at, requested_at)})
        return observation.model_copy(update={"frame": frame})

    async def act(self, session, request):
        owner = self._owner(session.session_id, session.scope)
        if owner.lease.lease_id != session.lease_id or not owner.ready:
            raise ResourceConflict("original AWS browser lease differs")
        with native_dispatch(session, request, AWS_DRIVER):
            async def invoke():
                async with self.provider.runtime.egress.operation(session, request.action_id) as current:
                    return await self._rpc(owner, "act",
                        {"session": self._wire(session), "request": request.model_dump(mode="json")}, current)

            result = await await_owned_operation(invoke(), name="original-aws-browser-action",
                                                  cancel_on_caller_cancellation=True, retain_originals=True)
            return _record(ActionReceipt, raise_driver_borrow_outcome(result, operation="original AWS browser action",
                                                                    retain_originals=True))

    async def action_status(self, session, action_id):
        return _record(ActionReceipt, await self._session_rpc(session, "action_status", priority=True, action_id=action_id))

    async def control(self, session, request):
        return self._session(await self._session_rpc(session, "control", priority=True, request=request.model_dump(mode="json")))

    def workspace_transfer(self):
        return WorkspaceTransferClient(self._workspace)

    async def _workspace(self, session, operation, arguments):
        owner = self._owner(session.session_id, session.scope)
        if owner.lease.lease_id != session.lease_id or not owner.ready:
            raise ResourceConflict("original AWS browser lease differs")
        transfer_id = workspace_transfer_id(arguments)
        value = {"session": self._wire(session), "operation": operation, "arguments": arguments}
        if operation in {"release_export", "abort_import"}:
            if transfer_id not in owner.workspace_attempts:
                raise ResourceNotFound("original AWS workspace transfer unavailable")
            return await self._rpc(owner, "workspace", value, lambda: self._owner(session.session_id, session.scope))
        async def invoke():
            async with self.provider.runtime.egress.transfer_operation(session, transfer_id) as current:
                if operation in {"prepare_export", "prepare_import"}:
                    if transfer_id not in owner.workspace_attempts and len(owner.workspace_attempts) >= 64:
                        raise ResourceUnsupported("original AWS workspace transfer limit")
                    owner.workspace_attempts.add(transfer_id)
                return await self._rpc(owner, "workspace", value, current)
        result = await await_owned_operation(invoke(), name="original-aws-browser-workspace",
                                              cancel_on_caller_cancellation=True, retain_originals=True)
        return raise_driver_borrow_outcome(result, operation="original AWS browser workspace", retain_originals=True)


def computer_driver_factory(*, settings):
    if settings:
        raise ResourceUnsupported("AWS browser driver has no independent host settings")
    return AwsSsmBrowserDriver()


def bind_aws_visual_adapters(runtime):
    from .aws_ec2_launch import PROVIDER
    from .aws_provider import AwsEc2EnvironmentProvider
    provider = runtime.providers.get(PROVIDER)
    driver = runtime.drivers.get(AWS_DRIVER)
    if provider is None and driver is None:
        return
    if type(provider) is not AwsEc2EnvironmentProvider or type(driver) is not AwsSsmBrowserDriver:
        raise ResourceUnsupported("configure the original AWS visual provider and browser driver together")
    provider._bind(runtime, driver)
    driver.provider = provider
