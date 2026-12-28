"""Shared helpers for endpoint modules."""

from typing import Mapping

from fastapi import HTTPException, Request
from pydantic import BaseModel

from kestrel_sovereign.agent.invocation import (
    InvocationProvenance,
    InvocationIdentityConflictError,
    invocation_id_response_header,
    request_provenance,
    resolve_transport_invocation_id,
    validate_invocation_id,
)
from kestrel_sovereign.api_errors import ApiHTTPException
from kestrel_sovereign.features.security.hooks import reserved_session_id
from kestrel_sovereign.features.security.policy_authority import (
    SECURITY_OPERATOR_AUTH_METHODS,  # noqa: F401 - re-exported for callers of this module
    SECURITY_OPERATOR_MESSAGE,
    SECURITY_OPERATOR_REQUIRED,
    SOVEREIGN_AUTHORITY_MESSAGE,
    SOVEREIGN_AUTHORITY_REQUIRED,
    holds_policy_authority,
    is_security_operator,
    log_policy_decision,
)
from kestrel_sovereign.tools.effect_journal import logical_operation_key


def require_sovereign_host_lifecycle(request: Request):
    """Admit only the sovereign-key principal to host lifecycle mutations.

    A FastAPI dependency rather than a call inside a handler, and that
    placement is load-bearing: it runs before the handler body, so the
    refusal itself carries no state about what it refused. A check placed
    after a registry lookup would answer 404 for an unknown package and
    403 for a known one, making the refusal a probe.

    That is a property of the refusal, not a confidentiality guarantee
    about the surface. `GET /api/features` deliberately returns the whole
    catalogue with per-package status to any *authenticated* caller (it
    sits behind the auth middleware, unlike `/health` or `/metrics`), so
    a non-sovereign caller can already read what is installed and never
    needs a probe pair. Do not cite this as though it hid anything.

    Lives here, next to :func:`get_caller`, because it is the host's
    authority predicate and not one endpoint module's private helper.
    #3214 was what that privacy cost: `POST /api/features/{name}/install`
    documented "requires a sovereign agent — governed agents cannot
    install packages" and enforced nothing, while the predicate that
    would have said so sat in a sibling module guarding
    `POST /api/agents`.
    """

    if not caller_is_sovereign(request):
        raise HTTPException(
            status_code=403,
            detail="Sovereign authority is required.",
        )
    return get_caller(request)


def caller_is_sovereign(request: Request) -> bool:
    """Whether the caller would pass :func:`require_sovereign_host_lifecycle`.

    The same predicate, asked without raising, so a read can tell the
    console which controls to draw or which host view to fetch
    (``can_manage_features`` on the feature catalogue, #3234;
    ``can_view_node`` on the agent-local IPFS status, #3226). Absent or
    non-sovereign caller → False.

    This is a hint for the client, never the gate: a mutation or a
    host-scoped read still declares the dependency, which refuses before
    the handler body runs. The one other use is narrowing the reach of an
    operation every authenticated caller is admitted to — agent Stop
    cascades through signed descendants only for the sovereign (#3143) —
    where nothing is refused, so there is no probe to avoid.

    None of what this predicate admits stays inside one agent (a cascade
    reaches other agents, and the rest is host-wide), so it asks
    :attr:`~kestrel_sovereign.auth.CallerContext.has_host_authority`, which a
    delegated operator key does not hold (#4613).
    """
    caller = get_caller(request)
    return getattr(caller, "has_host_authority", False) is True


def require_security_operator(request: Request):
    """Admit a console operator to the security controls that grant nothing.

    Approving or denying one pending call, cancelling pending calls, turning
    global Auto off, clearing session overrides and revoking a remembered
    rule either spend authority once or take it away. A console login may do
    them. Anything that grants authority beyond the call in front of the
    operator is policy, and needs :func:`require_security_policy_authority`
    as well.
    """
    caller = get_caller(request)
    admitted = is_security_operator(caller)
    log_policy_decision(
        caller, gate="operator", action=_security_action(request),
        outcome="admitted" if admitted else "refused",
    )
    if not admitted:
        raise ApiHTTPException(
            403,
            code=SECURITY_OPERATOR_REQUIRED,
            message=SECURITY_OPERATOR_MESSAGE,
        )
    return caller


def require_security_policy_authority(request: Request):
    """Admit only the Sovereign to a change in an agent's security policy.

    Policy is whatever outlasts the call in front of the operator: a tool
    permission, a global Auto tier of ``session`` or ``always``, an approval
    scoped to the session or for good, a remembered auto-approve rule. A
    console login never holds it, whatever its email, because the login
    allowlist admits people and confers no authority (rv-security-routes-1).

    Declared as the dependency of a route whose every request is policy. A
    route whose body decides it (``/auto-mode``, ``/approve``) declares
    :func:`require_security_operator` and calls this first in its handler
    for the lasting variants.
    """
    caller = get_caller(request)
    admitted = holds_policy_authority(caller)
    log_policy_decision(
        caller, gate="policy", action=_security_action(request),
        outcome="admitted" if admitted else "refused",
    )
    if not admitted:
        raise ApiHTTPException(
            403,
            code=SOVEREIGN_AUTHORITY_REQUIRED,
            message=SOVEREIGN_AUTHORITY_MESSAGE,
        )
    return caller


def _security_action(request: Request) -> str:
    """Name a security request by its method and route template.

    The template, not the URL, so a request id or rule id in the path does
    not reach the log line.
    """
    route = request.scope.get("route")
    return f"{request.method} {getattr(route, 'path', None) or request.url.path}"


def sovereign_actor_id(request: Request) -> str:
    """Name the sovereign principal a host control-plane receipt is bound to.

    Called as the FIRST statement of a host Stop/Hold handler rather than as
    a dependency: those handlers resolve a target against the live inventory,
    so a refusal raised after that lookup would answer 404 for an unknown
    target and 403 for a known one, making the refusal a probe.

    One copy for both host doors — a durable receipt must not name the actor
    one way when Stop wrote it and another way when Hold did.
    """

    if not caller_is_sovereign(request):
        raise ApiHTTPException(
            status_code=403,
            code="sovereign_authority_required",
            message="Host control-plane authority is required.",
        )
    identity = get_caller(request).identity
    return identity if isinstance(identity, str) and identity.strip() else "api_key"


def get_caller(request: Request):
    """Return the CallerContext attached by the auth middleware, or None.

    Used by endpoints that hand off to ``agent.process_input`` /
    ``agent.process_input_streaming`` so that governance-command
    authorization (e.g. ``!safe-mode exit``, ``!reanchor-constitution``)
    is evaluated consistently regardless of which endpoint the caller
    reached.  The middleware that populates ``request.state.caller``
    lives in :mod:`server`.

    Returns ``None`` only when the middleware was bypassed — e.g. for
    webhooks or internal calls — which the command handler itself
    rejects as non-sovereign.
    """
    return getattr(request.state, "caller", None)


def resolve_request_invocation_id(
    request: Request,
    body: Mapping[str, object] | object | None,
) -> str:
    """Resolve the shared retry id for every HTTP turn-producing route."""
    try:
        return resolve_transport_invocation_id(
            body,
            request.headers.get("X-Request-ID"),
        )
    except ValueError as error:
        raise _invalid_request_id(error) from error


def validate_request_invocation_id(value: object) -> str:
    """Validate a present literal body/query request identity."""

    try:
        return validate_invocation_id(value)
    except ValueError as error:
        raise _invalid_request_id(error) from error


def reject_reserved_session_id(session_id: object) -> None:
    """Refuse a caller-supplied ``session_id`` that names a reserved id.

    The non-interactive ids tell the security hook that no human is attached,
    so a request that could set one would have its own approvals refused and
    its history filed under a label owned by internal callers (#3284). Called
    before the turn is registered, so a refusal leaves no request state.
    """
    reserved = reserved_session_id(session_id)
    if reserved is None:
        return
    raise ApiHTTPException(
        status_code=400,
        code="reserved_session_id",
        message=(
            f"session_id '{reserved}' is reserved for the agent's "
            "non-interactive callers and cannot be set by a request. Omit "
            "session_id, or start a conversation with "
            "POST /api/conversations/new and use the id it returns."
        ),
    )


def _invalid_request_id(error: ValueError) -> ApiHTTPException:
    conflict = isinstance(error, InvocationIdentityConflictError)
    return ApiHTTPException(
        status_code=400,
        code="conflicting_request_id" if conflict else "invalid_request_id",
        message=str(error) if conflict else (
            "request_id must be a non-empty valid Unicode string no "
            f"longer than 256 characters: {error}"
        ),
    )


def request_invocation_provenance(
    request: Request,
    *,
    source_locator: str,
    body: Mapping | BaseModel,
    fallback_actor: str | None = None,
) -> InvocationProvenance:
    """Bind authenticated actor and transport provenance for one HTTP turn.

    Payload fields such as a bridge ``sender_id`` are intentionally excluded:
    they are gateway content, not an authenticated authority claim. A missing
    authenticated identity remains ``None`` unless an endpoint supplies a
    fixed, trusted service principal for its own authentication lane.
    """
    caller = get_caller(request)
    actor = getattr(caller, "identity", None)
    if not isinstance(actor, str) or not actor:
        actor = fallback_actor
    original = body.model_dump(mode='json') if isinstance(body, BaseModel) else dict(body)
    original = {key: value for key, value in original.items()
        if key not in {'request_id', 'invocation_id', 'id', 'user_passphrase'}}
    original['session_id'] = original.get('session_id')
    try:
        input_digest = logical_operation_key(['http-request-input-v1', original])
    except ValueError as error:
        raise ApiHTTPException(status_code=400, code='invalid_tool_effect_input',
            message='Request input must be canonical JSON.') from error
    return request_provenance(
        actor=actor,
        source_kind="http_request",
        source_locator=source_locator,
        input_digest=input_digest,
    )


async def prime_durable_stop_fence(
    request: Request,
    agent: object,
    invocation_id: str,
) -> bool:
    """Reinstall a durable exact-turn Stop before lifecycle registration.

    The in-memory reservation closes the live race between Stop and request
    registration. This lookup closes the longer restart/delivery-delay window:
    an acknowledged durable Stop remains authoritative even after that short
    reservation ages out. Stores without this optional query are retained for
    compatibility in tests and embedded deployments that do not expose Stop.
    """

    store = getattr(request.app.state, "stop_receipt_store", None)
    lookup = getattr(store, "has_acknowledged_turn_stop", None)
    if not callable(lookup):
        startup_error = getattr(
            request.app.state, "stop_receipt_store_error", ""
        )
        if isinstance(startup_error, str) and startup_error:
            raise ApiHTTPException(
                status_code=503,
                code="stop_evidence_unavailable",
                message=(
                    "Durable Stop evidence could not be checked before execution."
                ),
            )
        return False
    agent_id = getattr(agent, "agent_id", None)
    if not isinstance(agent_id, str) or not agent_id.strip():
        agent_id = "local-agent"
    try:
        stopped = await lookup(agent_id, invocation_id)
    except Exception as error:
        raise ApiHTTPException(
            status_code=503,
            code="stop_evidence_unavailable",
            message=(
                "Durable Stop evidence could not be checked before execution."
            ),
        ) from error
    if not isinstance(stopped, bool):
        raise ApiHTTPException(
            status_code=503,
            code="stop_evidence_unavailable",
            message="Durable Stop evidence returned an invalid result.",
        )
    if not stopped:
        return False
    reserve = getattr(type(agent), "reserve_request_cancellation", None)
    if not callable(reserve):
        raise ApiHTTPException(
            status_code=503,
            code="stop_fence_unavailable",
            message="The stopped request cannot be fenced safely.",
        )
    reserve(agent, invocation_id)
    return True


def stopped_invocation_http_error(invocation_id: str) -> ApiHTTPException:
    """Translate cooperative turn cancellation at a synchronous HTTP door."""

    return ApiHTTPException(
        status_code=409,
        code="request_stopped",
        message="Request stopped during execution.",
        headers={"X-Request-ID": invocation_id_response_header(invocation_id)},
    )


def invocation_was_self_fenced(agent: object, invocation_id: str) -> bool:
    """Whether infrastructure, rather than peer/operator Stop, ended a turn."""

    accessor = getattr(agent, "is_request_self_fenced", None)
    return bool(
        callable(accessor)
        and accessor(invocation_id) is True
    )


def self_fenced_invocation_http_error(
    invocation_id: str,
) -> ApiHTTPException:
    """Expose owner lease loss as retryable infrastructure unavailability."""

    return ApiHTTPException(
        status_code=503,
        code="invocation_owner_lease_lost",
        message="Invocation ownership was lost; retry the request.",
        headers={
            "Retry-After": "1",
            "X-Request-ID": invocation_id_response_header(invocation_id),
        },
    )


def cancelled_invocation_http_error(
    agent: object,
    invocation_id: str,
) -> ApiHTTPException:
    """Translate a cancellation marker without forging Stop provenance."""

    if invocation_was_self_fenced(agent, invocation_id):
        return self_fenced_invocation_http_error(invocation_id)
    return stopped_invocation_http_error(invocation_id)


def get_agent(request: Request):
    """Get the active KestrelAgent for this request.

    In multi-agent mode, the routing middleware sets request.state.agent
    based on the /api/agents/{name}/... path prefix.
    In single-agent mode, falls back to app.state.agent.

    Raises:
        HTTPException(503) if no agent is available.
    """
    # Multi-agent: middleware already resolved the agent
    agent = getattr(request.state, "agent", None)
    if agent is not None:
        return agent

    # Single-agent fallback
    agent = getattr(request.app.state, "agent", None)
    if agent is not None:
        return agent

    raise HTTPException(status_code=503, detail="Agent not initialized.")


def privacy_hides_persisted(storage) -> bool:
    """Whether persisted rows are outside the agent's current visible state."""
    privacy_config = getattr(storage, "privacy_config", None)
    return privacy_config is not None and (
        privacy_config.is_ephemeral() or privacy_config.uses_temp_storage()
    )
