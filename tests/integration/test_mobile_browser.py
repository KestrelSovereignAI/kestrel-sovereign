"""Authlib against a real TLS test issuer. No live identities or providers."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from socket import create_server
from urllib.parse import parse_qs, urlsplit

import pytest
import uvicorn
from authlib.oauth2.rfc7636.challenge import create_s256_code_challenge
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from joserfc import jwt
from joserfc.jwk import RSAKey
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from kestrel_sovereign.security.mobile_browser import (
    MobileBrowser,
    MobileBrowserDenied,
    MobileBrowserUnavailable,
    NativeAuthorization,
    RenderedDeviceApproval,
)
from kestrel_sovereign.security.mobile_credentials import MobileCredentialPolicy
from kestrel_sovereign.security.opaque_credentials import new_opaque_credential
from tests.integration.test_mobile_core_hosts import _test_tls_files

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
CLIENT_ID = "isolated-core-public-browser-proof"


@asynccontextmanager
async def local_issuer(tmp_path, *, origins=(), occupied_socket=None):
    trust, cert, pem_key = _test_tls_files(tmp_path / "issuer-tls")
    signing_key = RSAKey.import_key(rsa.generate_private_key(public_exponent=65537, key_size=2048)
        .private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()),
        {"kid": "fixture"})
    codes = {}
    browser_requests = {}
    secret = new_opaque_credential()

    with (occupied_socket or create_server(("127.0.0.1", 0))) as sock:
        origin = f"https://127.0.0.1:{sock.getsockname()[1]}"

        async def discovery(_request):
            return JSONResponse({"issuer": origin, "authorization_endpoint": origin + "/authorize",
                "token_endpoint": origin + "/token", "jwks_uri": origin + "/keys",
                "id_token_signing_alg_values_supported": ["RS256"]})

        async def keys(_request):
            return JSONResponse({"keys": [signing_key.as_dict(private=False)]})

        async def authorize(request):
            from urllib.parse import urlencode

            from starlette.responses import HTMLResponse, RedirectResponse
            if request.method == "GET":
                callback = request.query_params.get("redirect_uri")
                if (request.query_params.get("client_id") != CLIENT_ID
                        or callback not in {o + "/mobile/oauth/provider" for o in origins}):
                    return HTMLResponse("Unregistered callback", status_code=400)
                handle = new_opaque_credential()
                browser_requests[handle] = str(request.url)
                return HTMLResponse("<html lang=en><title>Synthetic sign-in</title><h1>Synthetic sign-in</h1>"
                    f"<form method=post action='/authorize'><input type=hidden name=handle value='{handle}'>"
                    "<button name=account value=synthetic-owner>Owner</button>"
                    "<button name=account value=synthetic-invitee>Invitee</button></form>")
            form = await request.form()
            if form["account"] not in {"synthetic-owner", "synthetic-invitee"}:
                return HTMLResponse("Unknown test account", status_code=400)
            original = browser_requests.pop(form["handle"])
            state, code = issue(original, form["account"])
            callback = parse_qs(urlsplit(original).query)["redirect_uri"][0]
            return RedirectResponse(callback + "?" + urlencode({"state": state, "code": code, "iss": origin}),
                                    status_code=303)

        async def app_link(_request):
            from starlette.responses import HTMLResponse
            return HTMLResponse("<!doctype html><title>Kestrel Mobile</title>", headers={
                "Referrer-Policy": "no-referrer", "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'none'",
            })

        async def token(request):
            headers = request.headers
            auth = headers.get("authorization", "")
            from authlib.oauth2.rfc6749.util import extract_basic_authorization
            assert auth.startswith("Basic ")
            assert extract_basic_authorization(headers) == (CLIENT_ID, secret)
            form = await request.form()
            code = form["code"]
            expected, claims = codes.pop(code)
            assert form["grant_type"] == "authorization_code"
            assert form["redirect_uri"] == expected["redirect_uri"]
            assert create_s256_code_challenge(form["code_verifier"]) == expected["code_challenge"]
            return JSONResponse({"access_token": new_opaque_credential(), "token_type": "Bearer", "expires_in": 60,
                "id_token": jwt.encode({"alg": "RS256", "kid": "fixture"}, claims, signing_key)})

        app = Starlette(routes=[Route("/.well-known/openid-configuration", discovery),
            Route("/authorize", authorize, methods=["GET", "POST"]), Route("/app-link", app_link),
            Route("/keys", keys), Route("/token", token, methods=["POST"])])
        server = uvicorn.Server(uvicorn.Config(app, ssl_certfile=str(cert), ssl_keyfile=str(pem_key),
                                               log_level="error", ws="none"))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(8):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Synthetic OIDC listener did not start")
                    await asyncio.sleep(0.01)

            def issue(url, subject, **claim_changes):
                parsed = urlsplit(url)
                assert (parsed.scheme, parsed.netloc, parsed.path) == ("https", urlsplit(origin).netloc, "/authorize")
                values = {name: vals[0] for name, vals in parse_qs(parsed.query).items()}
                assert values["scope"] == "openid email" and values["response_type"] == "code"
                assert values["code_challenge_method"] == "S256"
                claims = {"iss": origin, "aud": CLIENT_ID, "nonce": values["nonce"], "sub": subject,
                    "email": "same@example.invalid", "email_verified": True,
                    "iat": int(time.time()), "exp": int(time.time()) + 60}
                claims.update(claim_changes)
                code = new_opaque_credential()
                codes[code] = (values, claims)
                return values["state"], code

            yield origin, trust, secret, issue
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 10)


def browser_flow(origin, trust, secret, *, clock=time.monotonic, pending_limit=8):
    core = "https://isolated-core.invalid"
    app_link = "https://app.invalid/kestrel/callback"
    policy = MobileCredentialPolicy("kestrel-mobile", app_link, origin)
    fields = {"response_type": "code", "client_id": policy.client_id, "redirect_uri": app_link,
        "resource": core + "/api/mobile", "scope": "sessions:read sessions:continue", "state": new_opaque_credential(),
        "code_challenge": create_s256_code_challenge(new_opaque_credential()), "code_challenge_method": "S256"}
    browser = MobileBrowser(installation_id="fixture-host", origin=core, provider_issuer=origin,
        metadata_url=origin + "/.well-known/openid-configuration", provider_client=CLIENT_ID, provider_secret=secret,
        ca=trust, pending_limit=pending_limit, clock=clock)
    return browser, NativeAuthorization.parse(fields, policy, fields["resource"]), policy, fields


async def test_verified_subject_not_email_owns_one_use_browser_approval(tmp_path):
    async with local_issuer(tmp_path) as (issuer, trust, secret, issue):
        flow, request, _, _ = browser_flow(issuer, trust, secret)
        subjects = []
        for account in ("synthetic-owner", "synthetic-invitee"):
            cookie, location = await flow.start(request)
            state, code = issue(location, account)
            with pytest.raises(MobileBrowserDenied):
                flow.approval(cookie)
            with pytest.raises(MobileBrowserDenied):
                await flow.finish_provider(cookie, state=new_opaque_credential(), code=code)
            with pytest.raises(MobileBrowserDenied):
                await flow.finish_provider(new_opaque_credential(), state=state, code=code)
            csrf = await flow.finish_provider(cookie, state=state, code=code)
            with pytest.raises(MobileBrowserDenied):
                await flow.finish_provider(cookie, state=state, code=code)
            with pytest.raises(MobileBrowserDenied):
                flow.consume(cookie, csrf=new_opaque_credential())
            approved = flow.consume(cookie, csrf=csrf)
            subjects.append(approved.subject)
            assert approved.request is request
            with pytest.raises(MobileBrowserDenied):
                flow.consume(cookie, csrf=csrf)
        assert [item.subject for item in subjects] == ["synthetic-owner", "synthetic-invitee"]
        assert all(item.issuer == issuer and item.installation_id == "fixture-host" for item in subjects)


@pytest.mark.parametrize("change", ["issuer", "audience", "nonce", "expired"])
async def test_oidc_claim_checks_use_original_provider_attempt(tmp_path, change):
    async with local_issuer(tmp_path) as (issuer, trust, secret, issue):
        flow, request, _, _ = browser_flow(issuer, trust, secret)
        cookie, location = await flow.start(request)
        override = {"issuer": {"iss": "https://other.invalid"},
            "audience": {"aud": ["different-client"], "azp": CLIENT_ID},
            "nonce": {"nonce": new_opaque_credential()},
            "expired": {"exp": int(time.time()) - 1}}[change]
        state, code = issue(location, "synthetic-owner", **override)
        with pytest.raises(MobileBrowserDenied, match="not verified"):
            await flow.finish_provider(cookie, state=state, code=code)
        with pytest.raises(MobileBrowserDenied):
            flow.approval(cookie)


async def test_browser_max_pending_expiry_and_exact_native_client(tmp_path):
    async with local_issuer(tmp_path) as (issuer, trust, secret, issue):
        elapsed = [100.0]
        flow, request, policy, fields = browser_flow(issuer, trust, secret, pending_limit=1, clock=lambda: elapsed[0])
        for changed in ({"redirect_uri": "https://other.invalid/return"}, {"client_id": "wrong"},
            {"code_challenge_method": "plain"}, {"state": ""}, {"resource": "https://another.invalid/api/mobile"},
            {"client_secret": "must-not-use-a-mobile-client-secret"}):
            with pytest.raises(MobileBrowserDenied):
                NativeAuthorization.parse(fields | changed, policy, fields["resource"])
        cookie, location = await flow.start(request)
        state, code = issue(location, "synthetic-owner")
        with pytest.raises(MobileBrowserUnavailable):
            await flow.start(request)
        # Native attempts cannot consume the ordinary console login budget.
        assert await flow.start(None)
        with pytest.raises(MobileBrowserUnavailable):
            await flow.start(None)
        elapsed[0] += 301.0
        with pytest.raises(MobileBrowserDenied):
            await flow.finish_provider(cookie, state=state, code=code)
        assert await flow.start(request)


async def test_device_approval_cannot_expand_after_the_consent_page(tmp_path):
    async with local_issuer(tmp_path) as (issuer, trust, secret, issue):
        flow, request, _, _ = browser_flow(issuer, trust, secret)
        cookie, location = await flow.start(request)
        state, code = issue(location, "synthetic-owner")
        csrf = await flow.finish_provider(cookie, state=state, code=code)
        approval = flow.approval(cookie)
        shown = RenderedDeviceApproval(approval, 1, frozenset())
        changed = RenderedDeviceApproval(approval, 2, frozenset())
        with pytest.raises(MobileBrowserDenied):
            flow.consume_device(cookie, csrf=csrf, snapshot=shown)
        flow.render(cookie, shown)
        with pytest.raises(MobileBrowserDenied):
            flow.render(cookie, changed)
        with pytest.raises(MobileBrowserDenied):
            flow.consume_device(cookie, csrf=csrf, snapshot=changed)
        assert flow.consume_device(cookie, csrf=csrf, snapshot=shown) == approval
