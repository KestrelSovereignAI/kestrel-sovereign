"""Test-agent-only conformance operation owned by the invoke endpoint."""

import os
from typing import Any

from fastapi import Request
from pydantic import ValidationError

from kestrel_sovereign.agent.constitution import ConstitutionalCognitionAdmissionError
from kestrel_sovereign.agent.invocation import bind_async_invocation
from kestrel_sovereign.agent.runtime_start import (
    InputStorageUnavailableError,
    require_input_storage_ready,
)
from kestrel_sovereign.api_errors import ApiHTTPException
from kestrel_sovereign.auth import AuthMethod, CallerContext
from kestrel_sovereign.hold import require_turn_start_allowed
from kestrel_sovereign.llm.provider_policy import caller_call_override_scope
from kestrel_sovereign.llm.route_conformance import (
    ConformanceRequest,
    ConformanceUnavailable,
    run_conformance,
)
from kestrel_sovereign.privacy import PrivacyMode
from kestrel_sovereign.security.bootstrap_access import forwarding_header_names


def validate_conformance_invoke(request: Request, agent: Any, body: dict) -> ConformanceRequest:
    caller = getattr(request.state, "caller", None)
    did = getattr(agent, "did", None)
    if (
        os.environ.get("KESTREL_LIVE_TESTS") != "1"
        or not did
        or os.environ.get("KESTREL_ROUTE_CONFORMANCE_AGENT_DID") != did
        or getattr(agent, "is_test_instance", False) is not True
        or request.client is None
        or request.client.host not in {"127.0.0.1", "::1"}
        or "origin" in request.headers
        or forwarding_header_names(request.headers.keys())
        or type(caller) is not CallerContext
        or not caller.has_host_authority
        or caller.auth_method is not AuthMethod.API_KEY
        or not caller.credential_fingerprint
    ):
        raise ApiHTTPException(status_code=404, code="not_found", message="Not found.")

    if set(body) != {"route_conformance"}:
        raise ApiHTTPException(
            status_code=400, code="invalid_route_conformance",
            message="Supply only the synthetic route_conformance request.",
        )
    try:
        probe = ConformanceRequest.model_validate(body["route_conformance"])
    except ValidationError as error:
        raise ApiHTTPException(
            status_code=400, code="invalid_route_conformance",
            message="Invalid route, model, fixture revision, reasoning setting or budget.",
        ) from error
    if probe.expected_agent_did != did:
        raise ApiHTTPException(status_code=404, code="not_found", message="Not found.")
    return probe


@bind_async_invocation("request_id", track_request_lifecycle=True)
async def invoke_conformance(agent, probe, *, request_id, caller, invocation_provenance):
    await require_turn_start_allowed(agent)
    try:
        require_input_storage_ready(agent)
    except InputStorageUnavailableError as error:
        raise ApiHTTPException(
            status_code=409, code="route_conformance_unavailable",
            message="Conformance requires initialized agent storage.",
        ) from error
    async with agent._turn_lifecycle(), agent._get_privacy_transition_lock().policy_span():
        await require_turn_start_allowed(agent)
        try:
            await agent.require_cognition_admission()
        except ConstitutionalCognitionAdmissionError:
            # This read-only refusal can retire normally. Preserve other
            # execution-control errors and their custody evidence.
            raise ApiHTTPException(
                status_code=409, code="route_conformance_unavailable",
                message=("Conformance requires current constitutional admission. Resolve any "
                         "restriction and complete a normal audited turn before retrying."),
            ) from None
        if not getattr(agent, "observability_store", None) or agent.privacy_mode is not PrivacyMode.NORMAL:
            raise ApiHTTPException(
                status_code=409, code="route_conformance_unavailable",
                message="A test agent in normal privacy mode with observability storage is required.",
            )
        selector = f"{probe.route}/{probe.model}"
        try:
            with caller_call_override_scope(selector, caller, via="route_conformance"):
                result = await run_conformance(
                    agent.llm_service, probe, selector=selector, correlation_id=request_id,
                )
        except ConformanceUnavailable as error:
            raise ApiHTTPException(
                status_code=409, code="route_conformance_unavailable", message=str(error),
            ) from error
        await agent.record_route_conformance(result)
        return result
