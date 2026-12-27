"""Who may change an agent's security policy over HTTP.

Only the Sovereign may change policy: tool permissions, a global Auto tier
that lasts, an approval that lasts, a remembered rule. A console login (a
browser OAuth session or a ``/auth/token`` JWT) may still act once, or take
authority away: approve or deny one call, turn Auto off, cancel pending
calls, clear session overrides, revoke a remembered rule. Transport callers
and anonymous requests may do none of it.

The table runs through the real server app and its auth middleware, so the
caller each credential becomes is the one production builds.
"""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest
from starlette.requests import Request

from kestrel_sovereign.auth import AuthMethod, CallerContext
from kestrel_sovereign.endpoints import security as security_endpoints
from kestrel_sovereign.features.security.approval_queue import DecisionResult
from kestrel_sovereign.features.security.permissions import (
    PermissionLevel,
    PermissionStore,
)

API_KEY = "test-key"
JWT_SECRET = "test-jwt-secret-for-security-route-authority"
MEMBER = "member@example.test"

SOVEREIGN = "sovereign"
OAUTH = "oauth_session"
JWT = "jwt"
NOBODY = "no_credentials"

ALLOWED = 200
REFUSED = 403

# (method, path, body, {caller: expected status}). One row per decision the
# ruling names; a new mutating route must be added here and classified.
TABLE = [
    ("POST", "/api/security/permissions",
     {"feature": "BashFeature", "tool": "exec", "level": "auto"},
     {SOVEREIGN: ALLOWED, OAUTH: REFUSED, JWT: REFUSED}),
    ("POST", "/api/security/permissions",
     {"feature": "BashFeature", "tool": "exec", "level": "deny"},
     {OAUTH: REFUSED, JWT: REFUSED}),
    ("POST", "/api/security/permissions/feature",
     {"feature": "BashFeature", "level": "allow"},
     {SOVEREIGN: ALLOWED, OAUTH: REFUSED, JWT: REFUSED}),
    ("POST", "/api/security/auto-mode", {"scope": "always"},
     {SOVEREIGN: ALLOWED, OAUTH: REFUSED, JWT: REFUSED}),
    ("POST", "/api/security/auto-mode", {"scope": "session"},
     {SOVEREIGN: ALLOWED, OAUTH: REFUSED, JWT: REFUSED}),
    ("POST", "/api/security/auto-mode", {"scope": "off"},
     {SOVEREIGN: ALLOWED, OAUTH: ALLOWED, JWT: ALLOWED}),
    ("POST", "/api/security/approve",
     {"approval_id": "req-1", "approved": True, "scope": "once"},
     {SOVEREIGN: ALLOWED, OAUTH: ALLOWED, JWT: ALLOWED}),
    ("POST", "/api/security/approve",
     {"approval_id": "req-1", "approved": False, "scope": "once"},
     {OAUTH: ALLOWED, JWT: ALLOWED}),
    ("POST", "/api/security/approve",
     {"approval_id": "req-1", "approved": True, "scope": "session"},
     {SOVEREIGN: ALLOWED, OAUTH: REFUSED, JWT: REFUSED}),
    ("POST", "/api/security/approve",
     {"approval_id": "req-1", "approved": True, "scope": "always"},
     {SOVEREIGN: ALLOWED, OAUTH: REFUSED, JWT: REFUSED}),
    ("POST", "/api/security/approve",
     {"approval_id": "req-1", "approved": False, "scope": "always"},
     {OAUTH: REFUSED, JWT: REFUSED}),
    ("POST", "/api/security/approve",
     {"approval_id": "req-1", "approved": True, "scope": "once", "remember": True},
     {SOVEREIGN: ALLOWED, OAUTH: REFUSED, JWT: REFUSED}),
    ("POST", "/api/security/cancel/req-1", None,
     {SOVEREIGN: ALLOWED, OAUTH: ALLOWED, JWT: ALLOWED}),
    ("POST", "/api/security/cancel-all", None,
     {SOVEREIGN: ALLOWED, OAUTH: ALLOWED, JWT: ALLOWED}),
    ("POST", "/api/security/reset-session", None,
     {SOVEREIGN: ALLOWED, OAUTH: ALLOWED, JWT: ALLOWED}),
    ("DELETE", "/api/security/auto-approve/rules/1", None,
     {SOVEREIGN: ALLOWED, OAUTH: ALLOWED, JWT: ALLOWED}),
]

CASES = [
    pytest.param(method, path, body, caller, status,
                 id=f"{caller}-{method}-{path.rsplit('/api/security/', 1)[1]}-"
                    f"{(body or {}).get('scope') or (body or {}).get('level') or ''}"
                    f"{'-remember' if (body or {}).get('remember') else ''}"
                    f"{'-deny' if (body or {}).get('approved') is False else ''}")
    for method, path, body, expected in TABLE
    for caller, status in expected.items()
]


class _AgentManager:
    """Routes ``/api/agents/Claw/...`` to the one test agent."""

    def __init__(self, agent):
        self._agent = agent

    def get_agent(self, name):
        return self._agent if name.lower() == "claw" else None

    def list_agents(self):
        return {"Claw": self._agent}


@pytest.fixture
def host(tmp_path):
    """The real server app over a real permission store and a fake queue."""
    store = PermissionStore(str(tmp_path / "permissions.db"))

    async def seed():
        await store.initialize()
        await store.register_tool("BashFeature", "exec", PermissionLevel.ASK)
        await store.add_auto_approve_rule(pattern="git status", agent="Claw")

    asyncio.run(seed())
    queue = MagicMock(pending_requests=[])
    queue.submit_decision = AsyncMock(
        return_value=DecisionResult(in_memory=True, persisted=True)
    )
    queue.cancel_request = MagicMock(return_value=True)
    queue.cancel_all = MagicMock(return_value=0)
    agent = SimpleNamespace(
        features={"SecurityFeature": SimpleNamespace(
            permission_store=store, approval_queue=queue,
        )},
        name="Claw",
        operator_signal_producer=None,
    )

    from server import app

    @asynccontextmanager
    async def noop_lifespan(_app):
        yield

    original = {
        "lifespan": app.router.lifespan_context,
        "agent": getattr(app.state, "agent", None),
        "manager": getattr(app.state, "agent_manager", None),
    }

    @app.get("/_test/security-route-authority/login")
    async def _login(request: Request):
        request.session["user_email"] = MEMBER
        return {"ok": True}

    login_route = app.router.routes[-1]
    app.router.lifespan_context = noop_lifespan
    app.state.agent = agent
    app.state.agent_manager = _AgentManager(agent)
    env = {"KESTREL_API_KEY": API_KEY, "JWT_SECRET_KEY": JWT_SECRET}
    try:
        with patch.dict("os.environ", env):
            yield SimpleNamespace(app=app, store=store, queue=queue)
    finally:
        app.router.routes.remove(login_route)
        app.router.lifespan_context = original["lifespan"]
        app.state.agent = original["agent"]
        app.state.agent_manager = original["manager"]


def _client(host, caller):
    """A client that presents ``caller``'s credential on every request."""
    from kestrel_sovereign.endpoints.auth_oauth import _create_jwt

    client = TestClient(host.app)
    if caller == SOVEREIGN:
        client.headers["X-API-Key"] = API_KEY
    elif caller == JWT:
        client.headers["Authorization"] = f"Bearer {_create_jwt(MEMBER)}"
    elif caller == OAUTH:
        login = client.get(
            "/_test/security-route-authority/login",
            headers={"X-API-Key": API_KEY},
        )
        assert login.status_code == 200, login.text
    return client


def _state(host):
    """What a refused request must leave untouched."""
    store = host.store
    return {
        "auto_scope": store.get_global_auto_mode_scope(),
        "bash_exec": asyncio.run(store.get_permission("BashFeature", "exec")),
        "rules": len(asyncio.run(store.list_auto_approve_rules())),
        "decisions": host.queue.submit_decision.await_count,
        "cancels": host.queue.cancel_request.call_count + host.queue.cancel_all.call_count,
    }


@pytest.mark.parametrize("method, path, body, caller, expected", CASES)
def test_security_mutation_authority_through_the_real_app(
    host, method, path, body, caller, expected,
):
    with _client(host, caller) as client:
        before = _state(host)
        response = client.request(method, path, json=body)
        after = _state(host)

    assert response.status_code == expected, response.text
    if expected == REFUSED:
        assert after == before
        assert response.json()["detail"] == (
            "Changing security policy requires Sovereign authority."
        )


@pytest.mark.parametrize("caller, expected", [
    (SOVEREIGN, ALLOWED), (OAUTH, REFUSED), (JWT, REFUSED),
])
def test_agent_prefixed_alias_reaches_the_same_gate(host, caller, expected):
    with _client(host, caller) as client:
        response = client.post(
            "/api/agents/Claw/api/security/auto-mode", json={"scope": "always"},
        )

    assert response.status_code == expected, response.text
    assert host.store.get_global_auto_mode_scope() == (
        "always" if expected == ALLOWED else "off"
    )


def test_a_request_without_credentials_never_reaches_a_mutation(host):
    with _client(host, NOBODY) as client:
        for method, path, body, _expected in TABLE:
            response = client.request(method, path, json=body)
            assert response.status_code == 401, (method, path, response.text)
    assert host.store.get_global_auto_mode_scope() == "off"


def _request_from(caller):
    request = Request({"type": "http", "method": "POST", "path": "/", "headers": []})
    if caller is not None:
        request.state.caller = caller
    return request


OPERATORS = {
    "sovereign_key": CallerContext.sovereign(credential=API_KEY),
    "delegated_operator_key": CallerContext.delegated_operator("ask", "fingerprint"),
    "oauth_session": CallerContext.authenticated(MEMBER, AuthMethod.OAUTH_SESSION),
    "jwt": CallerContext.authenticated(MEMBER, AuthMethod.JWT),
}
NON_OPERATORS = {
    "a2a_transport": CallerContext.a2a_transport(),
    "mcp_transport": CallerContext.mcp_transport(),
    "mcp_oauth": CallerContext.authenticated("mcp:client", AuthMethod.MCP_OAUTH),
    "anonymous": CallerContext.anonymous(),
    "no_caller": None,
}


@pytest.mark.parametrize("caller", list(OPERATORS.values()), ids=list(OPERATORS))
def test_operator_gate_admits_console_credentials(caller):
    from kestrel_sovereign.endpoints.agent_helpers import require_security_operator

    assert require_security_operator(_request_from(caller)) is caller


@pytest.mark.parametrize("caller", list(NON_OPERATORS.values()), ids=list(NON_OPERATORS))
def test_operator_gate_refuses_transports_and_anonymous_callers(caller):
    from kestrel_sovereign.endpoints.agent_helpers import require_security_operator

    with pytest.raises(HTTPException) as refused:
        require_security_operator(_request_from(caller))
    assert refused.value.status_code == 403


@pytest.mark.parametrize(
    "caller",
    [c for name, c in {**OPERATORS, **NON_OPERATORS}.items() if name != "sovereign_key"],
    ids=[name for name in {**OPERATORS, **NON_OPERATORS} if name != "sovereign_key"],
)
def test_only_the_sovereign_holds_policy_authority(caller):
    from kestrel_sovereign.endpoints.agent_helpers import require_security_policy_authority

    with pytest.raises(HTTPException) as refused:
        require_security_policy_authority(_request_from(caller))
    assert refused.value.status_code == 403


def test_the_sovereign_key_holds_policy_authority():
    from kestrel_sovereign.endpoints.agent_helpers import require_security_policy_authority

    caller = OPERATORS["sovereign_key"]
    assert require_security_policy_authority(_request_from(caller)) is caller


# Routes whose body can ask for a lasting grant. They admit an operator and
# then require policy authority in the handler for the lasting variants.
POLICY_IN_HANDLER = {"/api/security/auto-mode", "/api/security/approve"}
POLICY_ROUTES = {"/api/security/permissions", "/api/security/permissions/feature"}


def _mutating_routes():
    for route in security_endpoints.router.routes:
        methods = set(getattr(route, "methods", ()) or ()) - {"GET", "HEAD", "OPTIONS"}
        if methods:
            yield route


def test_every_mutating_security_route_declares_exactly_one_gate():
    from kestrel_sovereign.endpoints.agent_helpers import (
        require_security_operator,
        require_security_policy_authority,
    )

    gates = {require_security_operator, require_security_policy_authority}
    seen = set()
    for route in _mutating_routes():
        declared = [d.call for d in route.dependant.dependencies if d.call in gates]
        assert len(declared) == 1, (route.path, declared)
        expected = (
            require_security_policy_authority if route.path in POLICY_ROUTES
            else require_security_operator
        )
        assert declared == [expected], route.path
        seen.add(route.path)
    assert POLICY_ROUTES | POLICY_IN_HANDLER <= seen
