"""First-party browser approval and scoped conversation HTTP routes."""

from __future__ import annotations

import asyncio
import html
import json
import re
from urllib.parse import parse_qsl, urlencode, urlsplit
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from kestrel_sovereign.a2a.transport_auth import A2A_TRANSPORT_KEY_HEADER
from kestrel_sovereign.constitution.genesis_audit import GenesisAuditError
from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.hold import HoldEnforcementUnavailableError, HoldTurnRefusal
from kestrel_sovereign.llm.error_handling import LLMError
from kestrel_sovereign.rate_limit import limiter
from kestrel_sovereign.security.mobile_browser import (
    MobileBrowserDenied,
    MobileBrowserUnavailable,
    NativeAuthorization,
    RenderedDeviceApproval,
)
from kestrel_sovereign.security.mobile_credentials import (
    MobileApprovedConsent,
    MobileCredentialLimit,
)
from kestrel_sovereign.security.mobile_scope import (
    MobileConversationOperation as Operation,
)
from kestrel_sovereign.security.mobile_scope import (
    MobileConversationPermission,
    MobileSubject,
)
from kestrel_sovereign.security.mobile_session_store import (
    MobileAuthorityUnavailable,
    MobileSessionUnavailable,
)
from kestrel_sovereign.security.private_delivery import PRIVATE_RESPONSE_HEADERS
from kestrel_sovereign.security.shared_account_policy import BrowserAccountTier
from kestrel_sovereign.storage.db.interface import DatabaseError

router = APIRouter(include_in_schema=False)
_FLOW = "__Secure-kestrel_device_flow"
_BODY_MAX = 16384
_HEADERS = {**PRIVATE_RESPONSE_HEADERS, "Content-Security-Policy":
            "default-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"}
_SCOPES = {"sessions:read": Operation.READ, "sessions:continue": Operation.CONTINUE}
_DELIVERY = "kestrel.core_mobile_delivery"


def browser_lane(path: str) -> bool:
    return path == "/mobile/oauth" or path.startswith("/mobile/oauth/")


def resource_lane(path: str) -> bool:
    return path == "/api/mobile" or path.startswith("/api/mobile/")


def _protected_device_delivery(path: str) -> bool:
    return path.startswith("/api/mobile/agents/")


def _reject(status: int, message: str) -> HTTPException:
    return HTTPException(status, message, headers=_HEADERS)


def owner_for(request: Request):
    owner = getattr(request.app.state, "core_mobile", None)
    host = request.headers.getlist("host")
    if (owner is None or request.scope.get("scheme") != "https"
            or host != [urlsplit(owner.settings.origin).netloc]
            or request.scope.get("root_path", "") or getattr(request.state, "agent", None) is not None):
        raise _reject(404, "Not found")
    try:
        owner.require_owner()
    except MobileAuthorityUnavailable:
        raise _reject(503, "Scope unavailable") from None
    return owner


def _one(pairs: list[tuple[str, str]]) -> dict[str, str]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise _reject(400, "Invalid request")
    return fields


async def _bytes(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _BODY_MAX:
            raise _reject(413, "Request is too large")
        body.extend(chunk)
    return bytes(body)


async def _form(request: Request) -> dict[str, str]:
    if request.headers.get("content-type", "").split(";")[0] != "application/x-www-form-urlencoded":
        raise _reject(400, "Invalid request")
    try:
        return _one(parse_qsl((await _bytes(request)).decode("ascii"), keep_blank_values=True,
                              strict_parsing=True, max_num_fields=16))
    except ValueError:
        raise _reject(400, "Invalid request") from None


def _operations(raw: str) -> frozenset[Operation]:
    strings = raw.split(" ")
    if any(item not in _SCOPES for item in strings) or len(set(strings)) != len(strings):
        raise _reject(400, "Invalid scope")
    operations = frozenset(_SCOPES[item] for item in strings)
    if Operation.CONTINUE in operations and Operation.READ not in operations:
        raise _reject(400, "Continuing a chat requires read access")
    return operations


def _web_redirect(url: str, cookie: str):
    response = RedirectResponse(url, status_code=303, headers=_HEADERS)
    response.set_cookie(_FLOW, cookie, httponly=True, secure=True, samesite="lax", path="/mobile/oauth", max_age=300)
    return response


@router.get("/mobile/oauth/metadata")
async def metadata(request: Request):
    owner = owner_for(request)
    issuer = owner.credentials.issuer
    return JSONResponse({"installation_id": owner.sessions.installation_id, "issuer": issuer,
        "resource": owner.credentials.resource, "authorization_endpoint": issuer + "/authorize",
        "token_endpoint": issuer + "/token", "revocation_endpoint": issuer + "/revoke",
        "authorization_response_iss_parameter_supported": True,
        "code_challenge_methods_supported": ["S256"]}, headers=_HEADERS)


@router.get("/mobile/oauth/authorize")
@limiter.limit("6/minute")
async def authorize(request: Request):
    owner = owner_for(request)
    if len(request.scope["query_string"]) > _BODY_MAX:
        raise _reject(400, "Invalid request")
    try:
        native = NativeAuthorization.parse(_one(request.query_params.multi_items()),
                                           owner.credentials._policy, owner.credentials.resource)
        _operations(native.scope)
        cookie, location = await owner.browser.start(native)
    except MobileBrowserDenied:
        raise _reject(400, "Invalid device authorization request") from None
    except MobileBrowserUnavailable:
        raise _reject(503, "Browser authorization unavailable") from None
    return _web_redirect(location, cookie)


@router.get("/mobile/oauth/web")
@limiter.limit("6/minute")
async def start_web(request: Request):
    owner = owner_for(request)
    if request.scope["query_string"]:
        raise _reject(400, "Invalid request")
    try:
        cookie, location = await owner.browser.start(None)
    except MobileBrowserUnavailable:
        raise _reject(503, "Browser authorization unavailable") from None
    return _web_redirect(location, cookie)


@router.get("/mobile/oauth/provider")
async def provider_callback(request: Request):
    owner = owner_for(request)
    if len(request.scope["query_string"]) > _BODY_MAX:
        raise _reject(400, "Invalid request")
    query = _one(request.query_params.multi_items())
    if "code" not in query or "state" not in query or "error" in query:
        raise _reject(400, "Browser sign-in failed")
    if "iss" in query and query["iss"] != owner.settings.provider_issuer:
        raise _reject(400, "Browser sign-in failed")
    cookie = request.cookies.get(_FLOW, "")
    try:
        csrf = await owner.browser.finish_provider(cookie, state=query["state"], code=query["code"])
        approval = owner.browser.approval(cookie)
        admission = await owner.accounts.resolve(approval.subject)
        if admission is None:
            raise MobileBrowserDenied("Account is not enrolled")
        if approval.request is None:
            verified = owner.browser.consume(cookie, csrf=csrf)
            request.session.clear()
            request.session["core_mobile_web_account"] = [verified.subject.installation_id, verified.subject.issuer,
                verified.subject.subject, admission.generation]
            if admission.tier is BrowserAccountTier.OWNER:
                # Constrain this to the existing console browser account;
                # verified email is not used for the distinct enrolled tier.
                from kestrel_sovereign.endpoints.auth_oauth import _email_authorized
                email = (verified.display_email or "").lower()
                if not email or not _email_authorized(email):
                    request.session.clear()
                    raise MobileBrowserDenied("Web account is not permitted")
                request.session["user_email"] = email
            response = RedirectResponse("/" if admission.tier is BrowserAccountTier.OWNER
                else "/api/mobile/web/conversations", status_code=303, headers=_HEADERS)
            response.delete_cookie(_FLOW, path="/mobile/oauth", secure=True, httponly=True)
            return response
        return RedirectResponse("/mobile/oauth/consent", status_code=303, headers=_HEADERS)
    except MobileBrowserDenied:
        raise _reject(403, "Browser sign-in failed") from None


async def _consent(request: Request):
    owner = owner_for(request)
    try:
        approval = owner.browser.approval(request.cookies.get(_FLOW, ""))
        if approval.request is None:
            raise MobileBrowserDenied("Device authorization unavailable")
        account = await owner.accounts.resolve(approval.subject)
        if account is None:
            raise MobileBrowserDenied("Device authorization unavailable")
        if account.tier is BrowserAccountTier.OWNER:
            from kestrel_sovereign.endpoints.auth_oauth import _email_authorized
            if not approval.display_email or not _email_authorized(approval.display_email.lower()):
                raise MobileBrowserDenied("Device authorization unavailable")
        permissions = await owner.permissions(approval.subject, _operations(approval.request.scope))
        if not permissions:
            raise MobileBrowserDenied("Device authorization unavailable")
        return owner, approval, account, permissions
    except (MobileBrowserDenied, MobileSessionUnavailable):
        raise _reject(403, "Device authorization unavailable") from None


@router.get("/mobile/oauth/consent")
async def consent(request: Request):
    owner, approval, account, permissions = await _consent(request)
    try:
        owner.browser.render(request.cookies.get(_FLOW, ""), RenderedDeviceApproval(approval, account.generation, permissions))
    except MobileBrowserDenied:
        raise _reject(403, "Device authorization changed") from None
    names = {"read": "Read conversation", "continue": "Continue conversation"}
    count = len({p.session_id for p in permissions})
    rows = "".join(f"<li>{names[op]}</li>" for op in sorted({p.operation.value for p in permissions}))
    # Chromium extends form-action to the POST's redirects. Permit the
    # registered callback here as well as the same-origin consent POST.
    # Registration and the actual redirect are still exact-match verified.
    callback = approval.request.redirect_uri
    csp = {**_HEADERS, "Content-Security-Policy": _HEADERS["Content-Security-Policy"] + " " + callback}
    return HTMLResponse("<!doctype html><html lang=en><title>Connect Kestrel Mobile</title>"
        f"<main><h1>Connect Kestrel Mobile</h1><p>Allow this device to access {count} existing conversation(s).</p>"
        f"<ul>{rows}</ul><form action='/mobile/oauth/consent' method='post'>"
        f"<input type='hidden' name='csrf' value='{html.escape(approval.csrf)}'>"
        "<button name='decision' value='approve'>Connect device</button>"
        "<button name='decision' value='deny'>Cancel</button></form></main>", headers=csp)


@router.post("/mobile/oauth/consent")
async def consent_post(request: Request):
    owner = owner_for(request)
    origins = request.headers.getlist("origin")
    browser_provenance = request.headers.getlist("sec-fetch-site")
    # With Referrer-Policy: no-referrer a browser navigation form POST can
    # send Origin: null. Require the browser's same-origin verdict in that
    # case, in addition to the original cookie and one-use CSRF value.
    if origins != [owner.settings.origin] and not (
            origins == ["null"] and browser_provenance == ["same-origin"]):
        raise _reject(403, "Device authorization unavailable")
    fields = await _form(request)
    if set(fields) != {"csrf", "decision"} or fields["decision"] not in {"approve", "deny"}:
        raise _reject(400, "Invalid request")
    _, approval, account, permissions = await _consent(request)
    # Consume after CSRF and identity checks; require the same pending object
    # after all awaits, so the displayed authorization cannot be substituted.
    try:
        snapshot = RenderedDeviceApproval(approval, account.generation, permissions)
        if owner.browser.consume_device(request.cookies.get(_FLOW, ""), csrf=fields["csrf"], snapshot=snapshot) is not approval:
            raise MobileBrowserDenied("Device authorization changed")
    except MobileBrowserDenied:
        raise _reject(403, "Device authorization unavailable") from None
    native = approval.request
    values = {"state": native.state, "iss": owner.credentials.issuer}
    if fields["decision"] == "deny":
        values["error"] = "access_denied"
    else:
        try:
            values["code"] = await owner.credentials.issue_code(MobileApprovedConsent(
                owner.credentials.issuer, native.resource, native.client_id, native.redirect_uri, approval.subject,
                permissions, native.challenge, account.generation))
        except (MobileCredentialLimit, MobileSessionUnavailable):
            raise _reject(403, "Device authorization unavailable") from None
    result = RedirectResponse(native.redirect_uri + "?" + urlencode(values), status_code=303, headers=_HEADERS)
    result.delete_cookie(_FLOW, path="/mobile/oauth", secure=True, httponly=True)
    return result


def _native_only(request: Request, *, allow_bearer: bool) -> str | None:
    if (request.headers.getlist("cookie") or request.headers.getlist("x-api-key")
            or request.headers.getlist(A2A_TRANSPORT_KEY_HEADER) or request.scope["query_string"]
            or request.headers.getlist("x-kestrel-ask-api-key")):
        raise _reject(401, "Device authentication required")
    authorization = request.headers.getlist("authorization")
    if not allow_bearer:
        if authorization:
            raise _reject(401, "Device authentication required")
        return None
    if len(authorization) != 1 or not re.fullmatch(r"Bearer [A-Za-z0-9_-]{43}", authorization[0]):
        raise _reject(401, "Device authentication required")
    return authorization[0][7:]


@router.post("/mobile/oauth/token")
async def token(request: Request):
    owner = owner_for(request)
    _native_only(request, allow_bearer=False)
    fields = await _form(request)
    common = {"grant_type", "client_id", "resource"}
    grant = fields.get("grant_type")
    pair = None
    if grant == "authorization_code" and set(fields) == (common | {"code", "redirect_uri", "code_verifier"}):
        pair = await owner.credentials.exchange_code(fields["code"], client_id=fields["client_id"],
            resource=fields["resource"], redirect_uri=fields["redirect_uri"], verifier=fields["code_verifier"])
    elif grant == "refresh_token" and set(fields) == (common | {"refresh_token"}):
        pair = await owner.credentials.rotate(fields["refresh_token"], client_id=fields["client_id"],
                                              resource=fields["resource"])
    if pair is None:
        return JSONResponse({"error": "invalid_grant"}, status_code=400, headers=_HEADERS)
    return JSONResponse({"token_type": "Bearer", "access_token": pair.access_token,
        "refresh_token": pair.refresh_token, "expires_in": pair.expires_in}, headers=_HEADERS)


@router.post("/mobile/oauth/revoke")
async def revoke(request: Request):
    owner = owner_for(request)
    _native_only(request, allow_bearer=False)
    fields = await _form(request)
    if set(fields) != {"token", "client_id", "resource"}:
        raise _reject(400, "Invalid request")
    await owner.credentials.revoke(fields["token"], client_id=fields["client_id"], resource=fields["resource"])
    return Response(status_code=200, headers=_HEADERS)


async def signed_web_account(request: Request, owner):
    raw = request.session.get("core_mobile_web_account")
    if not isinstance(raw, list) or len(raw) != 4:
        return None
    account = await owner.accounts.resolve(MobileSubject(*raw[:3]))
    return account if account is not None and raw[3] == account.generation else None


@router.get("/api/mobile/web/conversations")
async def web_conversations(request: Request):
    owner = owner_for(request)
    account = await signed_web_account(request, owner)
    if account is None or account.tier is not BrowserAccountTier.INVITED:
        raise _reject(401, "Browser sign-in required")
    permissions = await owner.permissions(account.subject, frozenset({Operation.READ, Operation.CONTINUE}))
    return JSONResponse({"permissions": [{"agent_id": p.agent_id, "session_id": str(p.session_id),
                                         "operation": p.operation.value} for p in permissions]}, headers=_HEADERS)


@router.get("/api/mobile/web/agents/{agent_id}/conversations/{session_id}")
async def web_invitation_history(request: Request, agent_id: str, session_id: str):
    owner = owner_for(request)
    account = await signed_web_account(request, owner)
    if account is None or account.tier is not BrowserAccountTier.INVITED:
        raise _reject(401, "Browser sign-in required")
    try:
        session = UUID(session_id)
        if str(session) != session_id:
            raise ValueError("canonical session required")
        rows = await owner.web_invitation_history(account, MobileConversationPermission(agent_id, Operation.READ, session))
    except (ValueError, MobileSessionUnavailable):
        raise _reject(404, "Session unavailable") from None
    return JSONResponse({"session_id": session_id, "messages": rows}, headers=_HEADERS)


async def _admit(request, agent_id: str, session_id: str, operation: Operation):
    owner = owner_for(request)
    bearer = _native_only(request, allow_bearer=True)
    try:
        session = UUID(session_id)
        if str(session) != session_id or len(agent_id) > 512:
            raise ValueError("canonical identifier required")
        scope = await owner.credentials.authorize_access(
            bearer, MobileConversationPermission(agent_id, operation, session))
        if scope is None:
            raise _reject(401, "Device authentication required")
        await owner.check(scope)
    except (ValueError, MobileSessionUnavailable):
        raise _reject(404, "Session unavailable") from None
    except (DatabaseError, MobileAuthorityUnavailable):
        raise _reject(503, "Scope unavailable") from None
    return owner, scope


class _FencedResponse(Response):
    """Own final ASGI admission, outside any buffering middleware.

    The server installs this reply under CoreMobileDeliveryMiddleware. Route
    code writes the response bytes but cannot admit them to the client.
    """

    def __init__(self, scope, value, *, headers=None):
        super().__init__(JSONResponse(value).body, media_type="application/json",
                         headers={**_HEADERS, **(headers or {})})
        self.binding = scope

    async def __call__(self, scope, receive, send):
        # Starlette's BaseHTTPMiddleware can pass a distinct scope mapping
        # into the router. State is retained across that inner copy.
        scope.setdefault("state", {})[_DELIVERY] = self.binding
        await super().__call__(scope, receive, send)


class CoreMobileDeliveryMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket" and getattr(scope["app"].state, "core_mobile", None) is not None:
            # No registered WebSocket capability in this constrained lane.
            # Out-of-tree feature sockets may otherwise trust a legacy cookie.
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http" or not resource_lane(scope["path"]):
            await self.app(scope, receive, send)
            return
        state = scope.setdefault("state", {})
        suppressed = False
        started = False
        pending_start = None

        async def guarded(message):
            nonlocal suppressed, started, pending_start
            if suppressed:
                return
            binding = state.get(_DELIVERY)
            if (binding is None and message["type"] == "http.response.start"
                    and 200 <= message["status"] < 300 and _protected_device_delivery(scope["path"])):
                suppressed = True
                await JSONResponse({"detail": "Scope unavailable"}, status_code=503,
                                   headers=_HEADERS)(scope, receive, send)
                return
            if binding is not None:
                if message["type"] == "http.response.start":
                    # A revoked reader must not learn even the protected
                    # response length. Keep headers with the first body.
                    pending_start = message
                    return
                owner = scope["app"].state.core_mobile
                try:
                    if owner is None:
                        raise MobileSessionUnavailable("Original Core unavailable")
                    await owner.check(binding)
                except (MobileSessionUnavailable, MobileAuthorityUnavailable, DatabaseError):
                    suppressed = True
                    if not started:
                        await JSONResponse({"detail": "Session unavailable"}, status_code=404,
                                           headers=_HEADERS)(scope, receive, send)
                    else:
                        # Do not claim a complete body with the original length.
                        # ASGI will terminate the interrupted HTTP response.
                        raise
                    return
                # The check's short SQL transaction has committed. Enter the
                # actual outer ASGI send directly; no queue or provider await
                # occurs between authorization and first transport admission.
                if pending_start is not None:
                    await send(pending_start)
                    pending_start = None
                    started = True
                    # A transport may suspend while writing the headers.
                    # Recheck before admitting any protected body bytes.
                    await owner.check(binding)
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        await self.app(scope, receive, guarded)


@router.get("/api/mobile/agents/{agent_id}/conversations/{session_id}")
async def history(request: Request, agent_id: str, session_id: str):
    owner, scope = await _admit(request, agent_id, session_id, Operation.READ)
    return _FencedResponse(scope, {"session_id": session_id,
        "messages": await owner.scoped_read(scope)}, headers={"X-Session-ID": session_id})


@router.post("/api/mobile/agents/{agent_id}/conversations/{session_id}/turn")
async def turn(request: Request, agent_id: str, session_id: str):
    owner, scope = await _admit(request, agent_id, session_id, Operation.CONTINUE)
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        raise _reject(400, "Invalid device request")
    try:
        value = json.loads(await _bytes(request), object_pairs_hook=_one)
    except (ValueError, UnicodeDecodeError):
        raise _reject(400, "Invalid device request") from None
    if (type(value) is not dict or set(value) != {"input"} or not isinstance(value["input"], str)
            or not value["input"].strip() or len(value["input"]) > 8192 or value["input"].lstrip().startswith("!")):
        raise _reject(400, "Invalid device request")
    if scope.grant_id in owner.work or len(owner.work) >= 8:
        raise _reject(429, "Device turn busy")
    task = asyncio.create_task(owner.reply(scope, value["input"]), name="core-mobile-turn")
    owner.work[scope.grant_id] = task
    try:
        row_id, reply = await task
    except asyncio.CancelledError:
        if asyncio.current_task().cancelling():
            raise
        raise _reject(403, "Device authority withdrawn") from None
    except MobileSessionUnavailable:
        raise _reject(404, "Session unavailable") from None
    except HoldTurnRefusal:
        raise _reject(403, "Scoped turn unavailable") from None
    except (MobileAuthorityUnavailable, DatabaseError, LLMError, GenesisAuditError, ExecutionAuthorityError,
            HoldEnforcementUnavailableError):
        raise _reject(503, "Scoped turn unavailable") from None
    finally:
        owner.work.pop(scope.grant_id, None)
    return _FencedResponse(scope, {"session_id": session_id, "id": row_id, "response": reply},
                           headers={"X-Session-ID": session_id})
