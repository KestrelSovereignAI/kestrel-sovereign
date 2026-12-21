"""
Unit tests for Google OAuth authentication endpoints and middleware.

Tests the OAuth flow, email allowlist, and session-based auth.
"""

import asyncio
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urljoin, urlsplit

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def oauth_env(monkeypatch):
    """Set OAuth environment variables for testing."""
    for name in tuple(os.environ):
        if name.startswith("OIDC_") or name in {
            "KESTREL_OAUTH_REDIRECT_URI", "KESTREL_OAUTH_TRUST_FORWARDED_HOST", "KESTREL_REQUIRE_OAUTH",
            "K_SERVICE", "K_REVISION",
        }:
            monkeypatch.delenv(name)
    env = {
        "GOOGLE_CLIENT_ID": "test-client-id.apps.googleusercontent.com",
        "GOOGLE_CLIENT_SECRET": "test-client-secret",
        "KESTREL_ALLOWED_EMAILS": "allowed@gmail.com,admin@gmail.com",
        "KESTREL_SESSION_SECRET": "test-session-secret-key",
        "KESTREL_API_KEY": "test-api-key-12345",
    }
    with patch.dict(os.environ, env):
        yield env


@pytest.fixture
def app(oauth_env):
    """Mount the production OAuth router without copying server middleware."""
    from starlette.middleware.sessions import SessionMiddleware
    from fastapi import FastAPI

    test_app = FastAPI()

    from kestrel_sovereign.endpoints.auth_oauth import router as auth_router, register_oauth
    test_app.include_router(auth_router)
    register_oauth(test_app)
    test_app.add_middleware(
        SessionMiddleware,
        secret_key="test-session-secret-key",
        session_cookie="kestrel_session",
    )
    return test_app


@pytest.fixture
def client(app):
    """Create a test client."""
    return TestClient(app)


def _discovery_document(issuer):
    return {
        "issuer": issuer,
        "authorization_endpoint": issuer + "/authorize",
        "token_endpoint": issuer + "/token",
        "jwks_uri": issuer + "/jwks",
    }


def _set_provider_transport(monkeypatch, provider_client, handler):
    import httpx2
    from authlib.integrations.httpx_client import AsyncOAuth2Client

    class ProviderHTTPClient(AsyncOAuth2Client):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, transport=httpx2.MockTransport(handler), **kwargs)

    monkeypatch.setattr(provider_client, "client_cls", ProviderHTTPClient)


@pytest.mark.parametrize("shell_name", ["bash", "zsh"])
def test_oidc_json_examples_can_be_sourced(shell_name, tmp_path):
    shell = shutil.which(shell_name)
    if shell is None:
        pytest.skip(f"{shell_name} is not installed")
    names = (
        "OIDC_MICROSOFT_SUBJECT_EMAILS",
        "OIDC_FACEBOOK_AUTHORIZATION_PARAMS",
        "OIDC_AMAZON_AUTHORIZATION_PARAMS",
        "OIDC_APPLE_AUTHORIZATION_PARAMS",
    )
    example = Path(__file__).resolve().parents[2] / ".env.example"
    prefixes = tuple(f"# {name}=" for name in names)
    settings = dict(
        line[2:].split("=", 1) for line in example.read_text(encoding="utf-8").splitlines()
        if line.startswith(prefixes)
    )
    assert settings.keys() == set(names)
    env_file = tmp_path / "oidc.env"
    env_file.write_text("".join(f"{name}={value}\n" for name, value in settings.items()), encoding="utf-8")
    verify_json = "import json, os, sys\nfor name in sys.argv[1:]:\n    assert isinstance(json.loads(os.environ[name]), dict)"
    completed = subprocess.run(
        [
            shell, "-c", 'set -a && source "$1" && shift && "$@"', "source-oidc-env",
            str(env_file), sys.executable, "-c", verify_json, *names,
        ],
        env={}, capture_output=True, text=True, timeout=10,
    )
    assert completed.returncode == 0, completed.stderr


class TestOAuthEndpoints:
    """Test OAuth login/callback/logout/me endpoints."""

    def test_login_redirects_to_google(self, client, app):
        """Test /auth/login redirects to Google OAuth."""
        google = app.state.sign_in_providers["google"]["client"]
        google.server_metadata.update(_discovery_document("https://accounts.google.com"), _loaded_at=1)
        resp = client.get("/auth/login", follow_redirects=False)
        assert resp.status_code in (302, 303)
        assert "accounts.google.com" in resp.headers.get("location", "")
        params = parse_qs(urlsplit(resp.headers["location"]).query)
        assert params["scope"] == ["openid email profile"]

    def test_logout_clears_session(self, client):
        """Test /auth/logout clears session and redirects."""
        resp = client.get("/auth/logout", follow_redirects=False)
        assert resp.status_code == 302
        assert "/auth/login" in resp.headers.get("location", "")

    def test_me_unauthenticated(self, client):
        """Test /auth/me returns 401 when not authenticated."""
        resp = client.get("/auth/me")
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "authentication_required"
        assert resp.json()["error"]["correlation_id"] == resp.headers[
            "X-Correlation-ID"
        ]

    @pytest.mark.parametrize(
        "path,request_kwargs,expected_status,expected_code",
        [
            (
                "/auth/token",
                {"json": {"email": "denied@gmail.com", "password": "wrong"}},
                403,
                "email_not_authorized",
            ),
            (
                "/auth/token",
                {"json": {"email": "allowed@gmail.com", "password": "wrong"}},
                401,
                "invalid_credentials",
            ),
            ("/auth/verify", {}, 401, "bearer_token_required"),
            (
                "/auth/verify",
                {"headers": {"Authorization": "Bearer invalid-token"}},
                401,
                "invalid_or_expired_token",
            ),
        ],
    )
    def test_json_auth_failures_use_canonical_envelope(
        self,
        client,
        path,
        request_kwargs,
        expected_status,
        expected_code,
    ):
        from kestrel_sovereign.rate_limit import limiter

        limiter.reset()
        if path.endswith("/token"):
            resp = client.post(path, **request_kwargs)
        else:
            resp = client.get(path, **request_kwargs)

        assert resp.status_code == expected_status
        assert resp.json()["error"]["code"] == expected_code
        assert resp.json()["error"]["correlation_id"] == resp.headers[
            "X-Correlation-ID"
        ]


class TestEmailAllowlist:
    """Test email allowlist enforcement."""

    def test_get_allowed_emails(self, oauth_env):
        """Test parsing of KESTREL_ALLOWED_EMAILS env var."""
        from kestrel_sovereign.endpoints.auth_oauth import _get_allowed_emails
        emails = _get_allowed_emails()
        assert emails == {"allowed@gmail.com", "admin@gmail.com"}

    def test_get_allowed_emails_empty(self):
        """Test empty allowlist returns empty set."""
        with patch.dict(os.environ, {"KESTREL_ALLOWED_EMAILS": ""}, clear=False):
            from kestrel_sovereign.endpoints.auth_oauth import _get_allowed_emails
            emails = _get_allowed_emails()
            assert emails == set()

    def test_get_allowed_emails_whitespace(self):
        """Test allowlist with extra whitespace."""
        with patch.dict(os.environ, {"KESTREL_ALLOWED_EMAILS": " a@b.com , c@d.com "}, clear=False):
            from kestrel_sovereign.endpoints.auth_oauth import _get_allowed_emails
            emails = _get_allowed_emails()
            assert emails == {"a@b.com", "c@d.com"}

    def test_get_allowed_emails_case_insensitive(self):
        """Test emails are lowercased."""
        with patch.dict(os.environ, {"KESTREL_ALLOWED_EMAILS": "User@Gmail.COM"}, clear=False):
            from kestrel_sovereign.endpoints.auth_oauth import _get_allowed_emails
            emails = _get_allowed_emails()
            assert emails == {"user@gmail.com"}

    def test_get_allowed_emails_semicolon_separator(self):
        """`;` works as separator (Cloud Run deploys can't use `,`)."""
        with patch.dict(os.environ, {"KESTREL_ALLOWED_EMAILS": "a@b.com;c@d.com"}, clear=False):
            from kestrel_sovereign.endpoints.auth_oauth import _get_allowed_emails
            emails = _get_allowed_emails()
            assert emails == {"a@b.com", "c@d.com"}

    def test_get_allowed_emails_mixed_separators(self):
        """Mixed `,` and `;` separators both work."""
        with patch.dict(os.environ, {"KESTREL_ALLOWED_EMAILS": "a@b.com, c@d.com;e@f.com"}, clear=False):
            from kestrel_sovereign.endpoints.auth_oauth import _get_allowed_emails
            emails = _get_allowed_emails()
            assert emails == {"a@b.com", "c@d.com", "e@f.com"}


class TestOAuthDisabled:
    """Test behavior when OAuth env vars are not set."""

    def test_login_returns_503_when_not_configured(self):
        """Test /auth/login returns 503 when Google OAuth is not configured."""
        from starlette.middleware.sessions import SessionMiddleware
        from fastapi import FastAPI
        from kestrel_sovereign.endpoints.auth_oauth import router as auth_router, register_oauth

        env = {"KESTREL_API_KEY": "test-key", "KESTREL_SESSION_SECRET": "test-secret"}
        with patch.dict(os.environ, env, clear=True):
            test_app = FastAPI()
            test_app.add_middleware(SessionMiddleware, secret_key="test-secret")
            test_app.include_router(auth_router)
            register_oauth(test_app)

            test_client = TestClient(test_app)
            resp = test_client.get("/auth/login", follow_redirects=False)
            assert resp.status_code == 503


class TestJwtAlgorithmConfusion:
    """Adversarial regressions for the JWT verification surface (PyJWT
    >=2.13.0 rejects a public-key JWK accepted as an HMAC secret, i.e. forged
    HS256 tokens). ``_verify_jwt`` pins ``algorithms=["HS256"]`` and must reject
    tokens signed with any other algorithm or key family."""

    def test_valid_hs256_roundtrips(self):
        from kestrel_sovereign.endpoints.auth_oauth import _create_jwt, _verify_jwt

        with patch.dict(os.environ, {"JWT_SECRET_KEY": "shhh-secret"}, clear=True):
            token = _create_jwt("allowed@gmail.com", "Al")
            payload = _verify_jwt(token)
            assert payload is not None
            assert payload["sub"] == "allowed@gmail.com"

    def test_none_algorithm_token_rejected(self):
        import jwt
        from kestrel_sovereign.endpoints.auth_oauth import _verify_jwt

        with patch.dict(os.environ, {"JWT_SECRET_KEY": "shhh-secret"}, clear=True):
            forged = jwt.encode({"sub": "attacker@evil.com"}, None, algorithm="none")
            assert _verify_jwt(forged) is None

    def test_pubkey_encode_as_hmac_secret_is_refused(self):
        """PyJWT >=2.13.0 refuses to even *encode* an HS256 token using an
        asymmetric public key as the HMAC secret — the encoder side of the
        algorithm-confusion advisory."""
        import jwt
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.hazmat.primitives import serialization

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pub_pem = key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        with pytest.raises(jwt.exceptions.InvalidKeyError):
            jwt.encode({"sub": "attacker@evil.com"}, pub_pem, algorithm="HS256")

    def test_rs256_public_key_as_hmac_secret_rejected(self):
        """The core advisory scenario built by hand (bypassing the fixed
        encoder): an HS256 token whose MAC key is an RSA public key PEM must
        not verify against our HS256-only decoder keyed on the real secret."""
        import base64
        import hashlib
        import hmac
        import json
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.hazmat.primitives import serialization
        from kestrel_sovereign.endpoints.auth_oauth import _verify_jwt

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pub_pem = key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )

        def b64u(raw: bytes) -> str:
            return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

        header = b64u(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
        body = b64u(json.dumps({"sub": "attacker@evil.com"}).encode())
        signing_input = f"{header}.{body}".encode()
        # Attacker MACs with the public key as the shared secret.
        sig = hmac.new(pub_pem, signing_input, hashlib.sha256).digest()
        forged = f"{header}.{body}.{b64u(sig)}"

        with patch.dict(os.environ, {"JWT_SECRET_KEY": "shhh-secret"}, clear=True):
            assert _verify_jwt(forged) is None


@pytest.mark.parametrize("mount_prefix", ["", "/mounted"])
def test_provider_picker_and_microsoft_redirect(app, client, monkeypatch, mount_prefix):
    from fastapi import FastAPI

    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    issuer = "https://login.microsoftonline.com/example-tenant/v2.0"
    monkeypatch.setenv("OIDC_PROVIDERS", "microsoft")
    monkeypatch.setenv("OIDC_MICROSOFT_METADATA_URL", issuer + "/.well-known/openid-configuration")
    monkeypatch.setenv("OIDC_MICROSOFT_CLIENT_ID", "microsoft-test-client")
    monkeypatch.setenv("OIDC_MICROSOFT_CLIENT_SECRET", "microsoft-test-secret")
    monkeypatch.setenv("OIDC_MICROSOFT_SUBJECT_EMAILS", '{"user-id":"allowed@gmail.com"}')
    monkeypatch.setenv("OIDC_MICROSOFT_SCOPES", "openid")
    register_oauth(app)
    microsoft = app.state.sign_in_providers["microsoft"]["client"]
    microsoft.server_metadata.update(_discovery_document(issuer), _loaded_at=1, scopes_supported=["openid"])

    if mount_prefix:
        host = FastAPI()
        host.mount(mount_prefix, app)
        client = TestClient(host)

    picker_path = mount_prefix + "/auth/login"
    picker = client.get(picker_path)
    assert "Sign in with Google" in picker.text
    microsoft_link = re.search(r'href="([^"]+)">Sign in with Microsoft', picker.text)
    assert microsoft_link is not None
    start = client.get(urljoin(picker_path, microsoft_link[1]), follow_redirects=False)
    assert start.status_code == 302
    url = urlsplit(start.headers["location"])
    assert url.netloc == "login.microsoftonline.com"
    params = parse_qs(url.query)
    assert params["scope"] == ["openid"]
    callback_path = mount_prefix + "/auth/callback/microsoft"
    assert params["redirect_uri"] == ["http://testserver" + callback_path]
    assert params["code_challenge_method"] == ["S256"]
    assert params["nonce"]
    assert client.get(callback_path + "?code=unused&state=unknown").status_code == 400


@pytest.mark.parametrize("named_mounts", [False, True], ids=["unnamed", "named"])
@pytest.mark.parametrize("entrypoint", ["derived", "host-alias", "path-alias"])
def test_browser_sign_in_through_two_mounted_auth_stacks(oauth_env, monkeypatch, named_mounts, entrypoint):
    import httpx2
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    from joserfc import jwt
    from joserfc.jwk import RSAKey
    from starlette.middleware.sessions import SessionMiddleware

    from kestrel_sovereign import server
    from kestrel_sovereign.endpoints.auth_oauth import register_oauth, router

    monkeypatch.setattr(server, "SERVE_UI", True)
    issuer = "https://issuer.example.test"
    fixed_callback = entrypoint != "derived"
    origin = "https://console.example.test" if fixed_callback else "http://testserver"
    callback_uri = origin + "/second/auth/callback/microsoft"
    settings = {
        "KESTREL_REQUIRE_OAUTH": "true",
        "OIDC_PROVIDERS": "microsoft",
        "OIDC_MICROSOFT_METADATA_URL": issuer + "/.well-known/openid-configuration",
        "OIDC_MICROSOFT_CLIENT_ID": "mounted-client",
        "OIDC_MICROSOFT_CLIENT_SECRET": "mounted-secret",
        "OIDC_MICROSOFT_SUBJECT_EMAILS": '{"operator":"allowed@gmail.com"}',
    }
    if fixed_callback:
        settings["OIDC_MICROSOFT_REDIRECT_URI"] = callback_uri
    for key, value in settings.items():
        monkeypatch.setenv(key, value)

    def mount_console(name):
        application = FastAPI()
        application.middleware("http")(server.auth_middleware)
        application.add_middleware(SessionMiddleware, secret_key=f"session-{name}", path=f"/{name}")
        application.include_router(router)
        register_oauth(application)

        @application.get("/", response_class=HTMLResponse)
        async def console():
            return "Owned console"

        host.mount(f"/{name}", application, name=name if named_mounts else None)
        return application

    host = FastAPI()
    mount_console("first")
    second = mount_console("second")
    browser = TestClient(host, follow_redirects=False)
    root = browser.get("/second/", headers={"Accept": "text/html"})
    assert root.status_code == 302 and root.headers["location"] == "/second/auth/login"
    assert browser.get("/second/auth/me").status_code == 401
    assert browser.get("/second/auth/callback/microsoft/extra").status_code == 401
    picker = browser.get(root.headers["location"])
    assert picker.status_code == 200
    link = re.search(r'href="([^"]+)">Sign in with Microsoft', picker.text)
    assert link is not None
    login_url = urljoin(root.headers["location"], link[1])
    if fixed_callback:
        alias_url = login_url if entrypoint == "host-alias" else origin + login_url.replace("/second/", "/first/", 1)
        redirect = browser.get(alias_url)
        assert redirect.status_code == 302
        assert redirect.headers["location"] == origin + login_url
        assert "set-cookie" not in redirect.headers
    login_url = origin + login_url

    provider = second.state.sign_in_providers["microsoft"]["client"]
    key = RSAKey.generate_key(parameters={"kid": "mounted-test"})
    provider.server_metadata.update(_discovery_document(issuer), _loaded_at=1, jwks={"keys": [key.as_dict()]})
    nonce = ""

    def issue_token(request):
        form = parse_qs(request.content.decode())
        assert form["redirect_uri"] == [callback_uri]
        now = int(time.time())
        token = jwt.encode({"alg": "RS256", "kid": "mounted-test"}, {
            "iss": issuer, "aud": provider.client_id, "sub": form["code"][0],
            "iat": now, "exp": now + 120, "nonce": nonce,
        }, key)
        return httpx2.Response(200, json={"id_token": token})

    _set_provider_transport(monkeypatch, provider, issue_token)
    for code, status in (("unmapped", 403), ("operator", 302)):
        start = browser.get(login_url)
        assert start.status_code == 302
        query = parse_qs(urlsplit(start.headers["location"]).query)
        assert query["redirect_uri"] == [callback_uri]
        assert "path=/second" in start.headers["set-cookie"]
        nonce = query["nonce"][0]
        response = browser.get(callback_uri, params={"code": code, "state": query["state"][0]})
        assert response.status_code == status
        if status == 403:
            assert 'href="/second/auth/login"' in response.text
        else:
            assert response.headers["location"] == "/second/"

    assert browser.get(origin + "/second/auth/me").json()["auth_method"] == "oauth"
    logout = browser.get(origin + "/second/auth/logout")
    assert logout.status_code == 302 and logout.headers["location"] == "/second/auth/login"
    assert browser.get(origin + "/second/auth/me").status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize(("origin", "callback_uri", "headers"), [
    ("http://console.example.test", "https://console.example.test/auth/callback", {"X-Forwarded-Proto": "https"}),
    ("http://127.0.0.1:4990", "http://127.0.0.1:4990/auth/callback", {}),
    ("http://[::1]:4990", "http://[::1]:4990/auth/callback", {}),
])
async def test_explicit_callback_on_current_proxy_or_loopback_host(app, monkeypatch, origin, callback_uri, headers):
    import httpx
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    monkeypatch.setenv("KESTREL_OAUTH_REDIRECT_URI", callback_uri)
    register_oauth(app)
    google = app.state.sign_in_providers["google"]["client"]
    google.server_metadata.update(_discovery_document("https://issuer.example.test"), _loaded_at=1)

    transport = httpx.ASGITransport(app=ProxyHeadersMiddleware(app))
    async with httpx.AsyncClient(transport=transport, base_url=origin) as browser:
        start = await browser.get("/auth/login", headers=headers, follow_redirects=False)
    assert start.status_code == 302
    assert parse_qs(urlsplit(start.headers["location"]).query)["redirect_uri"] == [callback_uri]
    assert start.headers["set-cookie"].startswith("kestrel_session=")


@pytest.mark.parametrize(("alias_prefix", "public_prefix", "callback_suffix"), [
    ("", "/console", "/auth/callback/google"),
    ("/alias", "", "/auth/callback"),
    ("/console", "/console", "/custom-issuer-callback"),
])
def test_fixed_callback_redirects_to_its_public_app_prefix(app, monkeypatch, alias_prefix, public_prefix, callback_suffix):
    from fastapi import FastAPI
    from starlette.routing import Host

    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    callback_uri = "https://console.example.test" + public_prefix + callback_suffix
    monkeypatch.setenv("KESTREL_OAUTH_REDIRECT_URI", callback_uri)
    register_oauth(app)
    google = app.state.sign_in_providers["google"]["client"]
    google.server_metadata.update(_discovery_document("https://issuer.example.test"), _loaded_at=1)

    def exposed_at(prefix):
        if not prefix:
            return app
        outer = FastAPI()
        outer.mount(prefix, app, name="console")
        return outer

    gateway = FastAPI()
    gateway.router.routes.extend([
        Host("alias.example.test", app=exposed_at(alias_prefix)),
        Host("console.example.test", app=exposed_at(public_prefix)),
    ])
    with TestClient(gateway, follow_redirects=False) as browser:
        redirect = browser.get("https://alias.example.test" + alias_prefix + "/auth/login")
        assert redirect.status_code == 302
        canonical_login = "https://console.example.test" + public_prefix + "/auth/login?provider=google"
        assert redirect.headers["location"] == canonical_login
        assert "set-cookie" not in redirect.headers
        start = browser.get(canonical_login)
        assert start.status_code == 302
        assert parse_qs(urlsplit(start.headers["location"]).query)["redirect_uri"] == [callback_uri]
        assert start.headers["set-cookie"].startswith("kestrel_session=")


@pytest.mark.asyncio
@pytest.mark.parametrize("callback_prefix", ["/console", "/%63onsole"])
async def test_fixed_callback_accepts_an_ingress_stripped_mount_prefix(app, monkeypatch, callback_prefix):
    import httpx

    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    origin = "https://console.example.test"
    callback_uri = origin + callback_prefix + "/auth/callback"
    monkeypatch.setenv("KESTREL_OAUTH_REDIRECT_URI", callback_uri)
    register_oauth(app)
    google = app.state.sign_in_providers["google"]["client"]
    google.server_metadata.update(_discovery_document("https://issuer.example.test"), _loaded_at=1)

    transport = httpx.ASGITransport(app=app, root_path="/console")
    async with httpx.AsyncClient(transport=transport, base_url=origin) as browser:
        start = await browser.get("/auth/login")
    assert start.status_code == 302
    assert parse_qs(urlsplit(start.headers["location"]).query)["redirect_uri"] == [callback_uri]
    assert start.headers["set-cookie"].startswith("kestrel_session=")


@pytest.mark.parametrize("fixed_callback", [False, True], ids=["derived", "fixed"])
@pytest.mark.parametrize(("peer", "forwarded_proto", "cloud_run", "starts_oauth"), [
    pytest.param("192.0.2.10", None, False, False, id="direct-http"),
    pytest.param("192.0.2.10", "https", False, False, id="untrusted-forwarded-proto"),
    pytest.param("127.0.0.1", "https", False, True, id="trusted-uvicorn-proxy"),
    pytest.param("192.0.2.10", None, True, True, id="cloud-run-without-proto"),
    pytest.param("192.0.2.10", "http", True, True, id="cloud-run-untrusted-proto"),
])
def test_callback_checks_the_public_scheme(
    app, monkeypatch, peer, forwarded_proto, cloud_run, starts_oauth, fixed_callback
):
    import uvicorn

    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    if cloud_run:
        monkeypatch.setenv("K_SERVICE", "console")
        monkeypatch.setenv("K_REVISION", "console-00001")
    issuer = "https://issuer.example.test"
    callback_uri = "https://console.example.test/auth/callback/microsoft"
    monkeypatch.setenv("OIDC_PROVIDERS", "microsoft")
    monkeypatch.setenv("OIDC_MICROSOFT_METADATA_URL", issuer + "/.well-known/openid-configuration")
    monkeypatch.setenv("OIDC_MICROSOFT_CLIENT_ID", "mounted-client")
    monkeypatch.setenv("OIDC_MICROSOFT_CLIENT_SECRET", "mounted-secret")
    monkeypatch.setenv("OIDC_MICROSOFT_SUBJECT_EMAILS", '{"operator":"allowed@gmail.com"}')
    if fixed_callback:
        monkeypatch.setenv("OIDC_MICROSOFT_REDIRECT_URI", callback_uri)
    register_oauth(app)
    microsoft = app.state.sign_in_providers["microsoft"]["client"]
    microsoft.server_metadata.update(_discovery_document(issuer), _loaded_at=1)

    config = uvicorn.Config(app, log_config=None)
    config.load()
    headers = {"X-Forwarded-Proto": forwarded_proto} if forwarded_proto else {}
    with TestClient(config.loaded_app, client=(peer, 55100), follow_redirects=False) as browser:
        start = browser.get("http://console.example.test/auth/login?provider=microsoft", headers=headers)
        assert start.status_code == 302
        if starts_oauth or not fixed_callback:
            assert start.headers["location"].startswith(issuer + "/authorize?")
            expected_callback = callback_uri if starts_oauth else callback_uri.replace("https://", "http://", 1)
            assert parse_qs(urlsplit(start.headers["location"]).query)["redirect_uri"] == [expected_callback]
            assert start.headers["set-cookie"].startswith("kestrel_session=")
        else:
            canonical_login = "https://console.example.test/auth/login?provider=microsoft"
            assert start.headers["location"] == canonical_login
            assert "set-cookie" not in start.headers
            assert browser.get(canonical_login).headers["location"].startswith(issuer + "/authorize?")


@pytest.mark.parametrize(("trust", "backend_host", "forwarded_hosts", "starts_oauth"), [
    pytest.param("true", "proxy.internal", ("console.example.test:443",), True, id="trusted-rewriting-proxy"),
    pytest.param("false", "proxy.internal", ("console.example.test",), False, id="untrusted-forwarded-host"),
    pytest.param("true", "console.example.test", ("alias.example.test",), False, id="public-alias"),
    pytest.param("true", "proxy.internal", ("console.example.test, alias.example.test",), False, id="host-list"),
    pytest.param("true", "proxy.internal", ("console.example.test", "alias.example.test"), False, id="duplicates"),
    pytest.param("true", "proxy.internal", ("console.example.test:invalid",), False, id="invalid-authority"),
    pytest.param("true", "console.example.test", (), True, id="direct-host-without-forwarded-header"),
])
def test_fixed_callback_behind_host_rewriting_proxy(
    app, client, monkeypatch, trust, backend_host, forwarded_hosts, starts_oauth
):
    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    canonical_origin = "https://console.example.test"
    callback_uri = canonical_origin + "/auth/callback"
    monkeypatch.setenv("KESTREL_OAUTH_REDIRECT_URI", callback_uri)
    monkeypatch.setenv("KESTREL_OAUTH_TRUST_FORWARDED_HOST", trust)
    register_oauth(app)
    issuer = "https://issuer.example.test"
    google = app.state.sign_in_providers["google"]["client"]
    google.server_metadata.update(_discovery_document(issuer), _loaded_at=1)

    headers = [("Host", backend_host), *(("X-Forwarded-Host", host) for host in forwarded_hosts)]
    result = client.get(canonical_origin + "/auth/login", headers=headers, follow_redirects=False)
    assert result.status_code == 302
    location = result.headers["location"]
    if starts_oauth:
        assert location.startswith(issuer + "/authorize?")
        assert parse_qs(urlsplit(location).query)["redirect_uri"] == [callback_uri]
        assert result.headers["set-cookie"].startswith("kestrel_session=")
    else:
        assert location == canonical_origin + "/auth/login?provider=google"
        assert "set-cookie" not in result.headers


@pytest.mark.parametrize("callback_uri", ["/auth/callback", "http://console.example.test/auth/callback"])
def test_explicit_callback_requires_https_outside_loopback(app, monkeypatch, callback_uri):
    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    monkeypatch.setenv("OIDC_GOOGLE_REDIRECT_URI", callback_uri)
    with pytest.raises(ValueError, match="OIDC_GOOGLE_REDIRECT_URI must be a valid HTTPS URL"):
        register_oauth(app)


def test_broker_routes_social_sign_in_on_the_same_issuer(app, client, monkeypatch):
    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    issuer = "https://cognito-idp.example.test/pool"
    routes = {
        "facebook": "Facebook", "amazon": "LoginWithAmazon", "apple": "SignInWithApple",
        "github": "GitHub", "whatsapp": "WhatsApp",
    }
    monkeypatch.setenv("OIDC_PROVIDERS", " ".join(routes))
    for provider, upstream in routes.items():
        prefix = f"OIDC_{provider.upper()}_"
        monkeypatch.setenv(f"{prefix}METADATA_URL", f"{issuer}/.well-known/openid-configuration")
        monkeypatch.setenv(f"{prefix}CLIENT_ID", "broker-client")
        monkeypatch.setenv(f"{prefix}CLIENT_SECRET", "broker-secret")
        monkeypatch.setenv(f"{prefix}SUBJECT_EMAILS", '{"broker-subject":"allowed@gmail.com"}')
        monkeypatch.setenv(f"{prefix}AUTHORIZATION_PARAMS", json.dumps({"identity_provider": upstream}))
    monkeypatch.setenv("OIDC_AMAZON_TOKEN_AUTH_METHOD", "client_secret_post")

    register_oauth(app)
    picker = client.get("/auth/login")
    for provider, upstream in routes.items():
        assert f"Sign in with {provider.title()}" in picker.text
        configured_client = app.state.sign_in_providers[provider]["client"]
        configured_client.server_metadata.update(
            _discovery_document(issuer),
            _loaded_at=1,
            authorization_endpoint="https://broker.example.test/oauth2/authorize",
        )
        actual_auth_method = configured_client.client_kwargs["token_endpoint_auth_method"]
        expected_auth_method = "client_secret_post" if provider == "amazon" else "client_secret_basic"
        assert actual_auth_method == expected_auth_method

        start = client.get(f"/auth/login?provider={provider}", follow_redirects=False)
        assert start.status_code == 302
        url = urlsplit(start.headers["location"])
        assert url.netloc == "broker.example.test"
        params = parse_qs(url.query)
        assert params["identity_provider"] == [upstream]
        assert params["redirect_uri"] == [f"http://testserver/auth/callback/{provider}"]
        assert params["response_type"] == ["code"]
        assert params["code_challenge_method"] == ["S256"]
        assert params["state"]
        assert params["nonce"]
        assert len(start.headers["set-cookie"]) < 4096


@pytest.mark.parametrize(
    ("profile", "claims", "status"),
    [
        pytest.param(
            "microsoft", {"oid": "operator-id", "aud": "different-client", "azp": "microsoft-test-client"},
            400, id="wrong-audience",
        ),
        pytest.param(
            "microsoft", {
                "oid": "operator-id",
                "aud": ["different-client", "another-client"],
                "azp": "microsoft-test-client",
            }, 400, id="no-matching-audience",
        ),
        pytest.param(
            "microsoft", {
                "oid": "operator-id",
                "aud": ["different-client", "microsoft-test-client"],
                "azp": "microsoft-test-client",
            }, 302, id="matching-audience-in-list",
        ),
        pytest.param(
            "microsoft", {"oid": "operator-id", "iss": "https://other.example.test"},
            400, id="wrong-issuer",
        ),
        pytest.param(
            "microsoft", {"oid": "operator-id", "nonce": "different-attempt"},
            400, id="wrong-nonce",
        ),
        ("microsoft", {"oid": "operator-id", "email": "other@example.com"}, 302),
        ("microsoft", {"oid": "unknown", "email": "allowed@gmail.com"}, 403),
        ("microsoft", {"oid": "denied-id"}, 403),
        ("google", {"email": "allowed@gmail.com", "email_verified": True}, 302),
        pytest.param("google_mapped", {"sub": "operator-id"}, 302, id="google-mapped-subject"),
        pytest.param(
            "google_mapped", {"sub": "unknown-id", "email": "allowed@gmail.com", "email_verified": True},
            403, id="google-unmapped-subject-with-verified-email",
        ),
        pytest.param(
            "microsoft", {
                "oid": "operator-id",
                "name": "🚀" * 100,
                "picture": "https://issuer.example.test/avatar?data=" + "x" * 3000,
            }, 302, id="oversized-profile-claims",
        ),
        pytest.param(
            "microsoft", {"oid": "operator-id", "name": [], "picture": {}},
            302, id="non-string-profile-claims",
        ),
        pytest.param("microsoft_canonical", {"oid": "operator-id"}, 302, id="canonical-host-session"),
        pytest.param(
            "microsoft_malformed", {"oid": "operator-id", "at_hash": "invalid-access-token-claim"},
            400, id="non-scalar-access-token-with-at-hash",
        ),
    ],
)
def test_sign_in_callback_applies_subject_and_email_policy(app, client, monkeypatch, profile, claims, status):
    import httpx2
    from authlib.oauth2.rfc7636 import create_s256_code_challenge
    from joserfc import jwt
    from joserfc.jwk import RSAKey

    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    issuer = "https://issuer.example.test"
    provider = profile.split("_", 1)[0]
    broker_context = "r" * 5000 if provider == "microsoft" and status == 302 else None
    canonical_host = profile == "microsoft_canonical"
    if canonical_host:
        monkeypatch.setenv("OIDC_MICROSOFT_REDIRECT_URI", "https://console.example.test/auth/callback/microsoft")
    if provider == "microsoft":
        settings = {
            "OIDC_PROVIDERS": "microsoft",
            "OIDC_MICROSOFT_METADATA_URL": issuer + "/.well-known/openid-configuration",
            "OIDC_MICROSOFT_CLIENT_ID": "microsoft-test-client",
            "OIDC_MICROSOFT_CLIENT_SECRET": "microsoft-test-secret",
            "OIDC_MICROSOFT_SUBJECT_CLAIM": "oid",
            "OIDC_MICROSOFT_SUBJECT_EMAILS": json.dumps(
                {"operator-id": "allowed@gmail.com", "denied-id": "denied@example.com"}
            ),
        }
        for name, value in settings.items():
            monkeypatch.setenv(name, value)
        if broker_context:
            monkeypatch.setenv(
                "OIDC_MICROSOFT_AUTHORIZATION_PARAMS", json.dumps({"login_hint": broker_context})
            )
        register_oauth(app)
    elif profile == "google_mapped":
        monkeypatch.setenv("OIDC_GOOGLE_SUBJECT_EMAILS", '{"operator-id":"allowed@gmail.com"}')
        monkeypatch.setenv("OIDC_GOOGLE_SCOPES", "openid")
        register_oauth(app)

    configured = app.state.sign_in_providers[provider]["client"]
    signing_key = RSAKey.generate_key(parameters={"kid": "provider-test"})
    configured.server_metadata.update(
        _discovery_document(issuer), _loaded_at=1, jwks={"keys": [signing_key.as_dict()]}
    )
    login_url = f"/auth/login?provider={provider}"
    if canonical_host:
        for origin in ("https://service.example.test", "http://service.example.test"):
            normalized = client.get(origin + login_url, follow_redirects=False)
            assert normalized.status_code == 302
            assert normalized.headers["location"] == "https://console.example.test" + login_url
            assert "set-cookie" not in normalized.headers
        login_url = normalized.headers["location"]
    start = client.get(login_url, follow_redirects=False)
    query = parse_qs(urlsplit(start.headers["location"]).query)
    if broker_context:
        assert query["login_hint"] == [broker_context]
        assert len(start.headers["set-cookie"]) < 4096
    now = int(time.time())
    display_name, picture = "Opérator", "https://issuer.example.test/avatar.png"
    id_token = jwt.encode(
        {"alg": "RS256", "kid": "provider-test"},
        {"iss": issuer, "aud": configured.client_id, "sub": "test-subject", "iat": now,
         "exp": now + 120, "nonce": query["nonce"][0], "name": display_name, "picture": picture, **claims},
        signing_key,
    )

    def issue_token(request):
        assert request.url.path == "/token"
        body = parse_qs(request.content.decode())
        assert body["redirect_uri"] == query["redirect_uri"]
        assert create_s256_code_challenge(body["code_verifier"][0]) == query["code_challenge"][0]
        access_token = {"unexpected": "object"} if profile == "microsoft_malformed" else "provider-token"
        return httpx2.Response(200, json={"id_token": id_token, "access_token": access_token,
                                        "token_type": "Bearer"})

    _set_provider_transport(monkeypatch, configured, issue_token)
    callback = urlsplit(query["redirect_uri"][0]).path
    profile_url = "/auth/me"
    if canonical_host:
        callback = query["redirect_uri"][0]
        profile_url = "https://console.example.test" + profile_url
    if provider == "google":
        assert callback == "/auth/callback"
    result = client.get(callback, params={"state": query["state"][0], "code": "test-code"},
                        follow_redirects=False)
    assert result.status_code == status
    profile_response = client.get(profile_url)
    if status == 302:
        assert len(result.headers["set-cookie"]) < 4096
        assert profile_response.json()["email"] == "allowed@gmail.com"
        assert profile_response.json()["auth_method"] == "oauth"
        assert profile_response.json()["name"] == ("" if "name" in claims else display_name)
        assert profile_response.json()["picture"] == ("" if "picture" in claims else picture)
    else:
        assert profile_response.status_code == 401


def test_discovery_transport_timeout_returns_502(app, client, monkeypatch):
    import httpx2

    google = app.state.sign_in_providers["google"]["client"]
    monkeypatch.setattr(google, "load_server_metadata", AsyncMock(side_effect=httpx2.ConnectTimeout("timeout")))
    assert client.get("/auth/login").status_code == 502


@pytest.mark.asyncio
async def test_concurrent_logins_share_failed_discovery_and_can_retry(app, monkeypatch):
    import httpx
    import httpx2

    provider = app.state.sign_in_providers["google"]["client"]
    load_metadata = provider.load_server_metadata
    login_count = 4
    waiters = 0
    requests = 0
    all_waiting = asyncio.Event()
    discovery_started = asyncio.Event()
    discovery_release = asyncio.Event()
    issuer = "https://issuer.example.test"

    async def track_discovery_waiter():
        nonlocal waiters
        waiters += 1
        if waiters == login_count:
            all_waiting.set()
        return await load_metadata()

    async def discovery_response(request):
        nonlocal requests
        requests += 1
        if requests == 1:
            discovery_started.set()
            await discovery_release.wait()
            return httpx2.Response(503)
        return httpx2.Response(200, json=_discovery_document(issuer))

    monkeypatch.setattr(provider, "load_server_metadata", track_discovery_waiter)
    _set_provider_transport(monkeypatch, provider, discovery_response)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as browser:
        async with asyncio.TaskGroup() as logins:
            responses = [logins.create_task(browser.get("/auth/login")) for _ in range(login_count)]
            async with asyncio.timeout(5):
                await discovery_started.wait()
                await all_waiting.wait()
            responses[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await responses[0]
            discovery_release.set()

        for response in responses[1:]:
            assert response.result().status_code == 502
            assert "location" not in response.result().headers
        assert requests == 1
        retry = await browser.get("/auth/login")
        assert retry.status_code == 302
        assert retry.headers["location"].startswith(issuer + "/authorize?")
        assert requests == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("issuer", None),
        ("issuer", "https://issuer.example.test/{tenantid}"),
        ("issuer", "https://issuer.example.test?tenant=example"),
        ("issuer", "https://issuer.example.test?"),
        ("authorization_endpoint", None),
        ("authorization_endpoint", "http://issuer.example.test/authorize"),
        ("token_endpoint", None),
        ("token_endpoint", "/token"),
        ("token_endpoint", "https://999.999.999.999/token"),
        ("jwks_uri", None),
        ("jwks_uri", 7),
        ("jwks_uri", "https://issuer.example.test:wrong/jwks"),
        ("jwks_uri", "https://issuer.example.test/jwks#"),
        ("jwks", {"keys": []}),
        ("client_id", "different-client"),
        ("client_secret", "different-secret"),
        ("update_token", True),
        ("scope", "email"),
        ("code_challenge_method", "plain"),
        ("token_endpoint_auth_method", "none"),
        ("id_token_signing_alg_values_supported", None),
        ("id_token_signing_alg_values_supported", 123),
        ("id_token_signing_alg_values_supported", "RS256"),
        ("id_token_signing_alg_values_supported", []),
        ("id_token_signing_alg_values_supported", ["RS256", 1]),
        ("id_token_signing_alg_values_supported", [""]),
        (None, ["discovery must be an object"]),
    ],
)
def test_invalid_discovery_cannot_start_an_oidc_attempt(app, client, monkeypatch, field, value):
    import httpx2

    valid_document = {
        **_discovery_document("https://issuer.example.test"),
        "scopes_supported": ["openid", "email"],
        "id_token_signing_alg_values_supported": ["RS256"],
    }
    if field is None:
        discovery = value
    else:
        discovery = dict(valid_document)
        if value is None and field != "id_token_signing_alg_values_supported":
            del discovery[field]
        else:
            discovery[field] = value
    google = app.state.sign_in_providers["google"]["client"]
    discovery_replies = iter((discovery, valid_document))
    _set_provider_transport(
        monkeypatch, google, lambda request: httpx2.Response(200, json=next(discovery_replies))
    )

    response = client.get("/auth/login", follow_redirects=False)
    assert response.status_code == 502
    assert "location" not in response.headers
    assert "set-cookie" not in response.headers
    recovered = client.get("/auth/login", follow_redirects=False)
    assert recovered.status_code == 302
    assert urlsplit(recovered.headers["location"]).netloc == "issuer.example.test"


@pytest.mark.parametrize(
    "invalid_jwks",
    [
        pytest.param({}, id="missing-keys"),
        pytest.param([], id="wrong-document-type"),
        pytest.param({"keys": []}, id="no-keys"),
        pytest.param({"keys": [{}]}, id="missing-key-type"),
    ],
)
def test_callback_recovers_after_malformed_provider_keys(app, client, monkeypatch, invalid_jwks):
    import httpx2
    from joserfc import jwt
    from joserfc.jwk import RSAKey

    issuer = "https://issuer.example.test"
    google = app.state.sign_in_providers["google"]["client"]
    google.server_metadata.update(_discovery_document(issuer), _loaded_at=1)
    signing_key = RSAKey.generate_key(parameters={"kid": "provider-test"})
    jwks_replies = iter((invalid_jwks, {"keys": [signing_key.as_dict()]}))
    nonce = None

    def provider_response(request):
        if request.url.path == "/jwks":
            return httpx2.Response(200, json=next(jwks_replies))
        assert request.url.path == "/token"
        now = int(time.time())
        id_token = jwt.encode(
            {"alg": "RS256", "kid": "provider-test"},
            {
                "iss": issuer,
                "aud": google.client_id,
                "sub": "test-subject",
                "email": "allowed@gmail.com",
                "email_verified": True,
                "iat": now,
                "exp": now + 120,
                "nonce": nonce,
            },
            signing_key,
        )
        return httpx2.Response(200, json={"id_token": id_token, "token_type": "Bearer"})

    _set_provider_transport(monkeypatch, google, provider_response)
    for expected_status in (400, 302):
        start = client.get("/auth/login", follow_redirects=False)
        assert start.status_code == 302
        query = parse_qs(urlsplit(start.headers["location"]).query)
        nonce = query["nonce"][0]
        response = client.get(
            "/auth/callback",
            params={"state": query["state"][0], "code": "test-code"},
            follow_redirects=False,
        )
        assert response.status_code == expected_status
        if expected_status == 400:
            assert "jwks" not in google.server_metadata
            assert client.get("/auth/me").status_code == 401

    assert client.get("/auth/me").json()["email"] == "allowed@gmail.com"


@pytest.mark.parametrize("port", ["wrong", "-1", "0", "65536"])
def test_registration_rejects_invalid_discovery_url_port(app, monkeypatch, port):
    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    monkeypatch.setenv("OIDC_PROVIDERS", "example")
    monkeypatch.setenv(
        "OIDC_EXAMPLE_METADATA_URL", f"https://issuer.example.test:{port}/.well-known/openid-configuration"
    )
    monkeypatch.setenv("OIDC_EXAMPLE_CLIENT_ID", "test-client")
    monkeypatch.setenv("OIDC_EXAMPLE_CLIENT_SECRET", "test-secret")
    monkeypatch.setenv("OIDC_EXAMPLE_SUBJECT_EMAILS", '{"subject":"operator@example.test"}')

    with pytest.raises(ValueError, match="OIDC_EXAMPLE_METADATA_URL"):
        register_oauth(app)


@pytest.mark.parametrize("scopes", ["", "email profile", "OpenID"])
def test_configured_scopes_must_include_openid(app, monkeypatch, scopes):
    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    monkeypatch.setenv("OIDC_GOOGLE_SCOPES", scopes)
    with pytest.raises(ValueError, match="OIDC_GOOGLE_SCOPES must include openid"):
        register_oauth(app)


def test_legacy_google_requires_email_scope_without_subject_mapping(app, monkeypatch):
    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    monkeypatch.setenv("OIDC_GOOGLE_SCOPES", "openid profile")
    with pytest.raises(ValueError, match="OIDC_GOOGLE_SCOPES must include email"):
        register_oauth(app)

    monkeypatch.setenv("OIDC_GOOGLE_SUBJECT_EMAILS", '{"operator-id":"operator@example.test"}')
    register_oauth(app)
    assert app.state.sign_in_providers["google"]["client"].client_kwargs["scope"] == "openid profile"


def test_legacy_google_rejects_an_explicitly_empty_subject_mapping(app, monkeypatch):
    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    monkeypatch.setenv("OIDC_GOOGLE_SUBJECT_EMAILS", "{}")
    with pytest.raises(ValueError, match="OIDC_GOOGLE_SUBJECT_EMAILS must contain at least one subject"):
        register_oauth(app)


@pytest.mark.parametrize(
    "response",
    [
        pytest.param({"access_token": "provider-token"}, id="missing-id-token"),
        pytest.param(
            {"access_token": "provider-token", "userinfo": {"email": "allowed@gmail.com", "email_verified": True}},
            id="raw-user-info",
        ),
        pytest.param({"id_token": None}, id="null-id-token"),
        pytest.param({"id_token": []}, id="invalid-id-token-type"),
        pytest.param({"id_token": "token", "expires_in": [60]}, id="invalid-expiry-type"),
        pytest.param({"id_token": "token", "expires_in": []}, id="empty-list-expiry"),
    ],
)
def test_callback_rejects_incomplete_or_malformed_provider_token_response(app, client, monkeypatch, response):
    import httpx2

    google = app.state.sign_in_providers["google"]["client"]
    google.server_metadata.update(_discovery_document("https://issuer.example.test"), _loaded_at=1)

    def provider_response(request):
        assert request.url.path == "/token"
        return httpx2.Response(200, json=response)

    _set_provider_transport(monkeypatch, google, provider_response)
    start = client.get("/auth/login", follow_redirects=False)
    query = parse_qs(urlsplit(start.headers["location"]).query)
    callback = client.get("/auth/callback", params={"state": query["state"][0], "code": "test-code"})
    assert callback.status_code == 400
    assert client.get("/auth/me").status_code == 401


def test_callback_requires_authlib_parsed_claims_even_when_id_token_field_is_present(app, client, monkeypatch):
    import httpx2

    google = app.state.sign_in_providers["google"]["client"]
    google.server_metadata.update(_discovery_document("https://issuer.example.test"), _loaded_at=1)
    save_authorize_data = google.save_authorize_data

    async def save_preexisting_session_data(request, **kwargs):
        kwargs.pop("nonce")
        await save_authorize_data(request, **kwargs)

    def provider_response(request):
        assert request.url.path == "/token"
        return httpx2.Response(200, json={
            "id_token": "unparsed-token",
            "userinfo": {"email": "allowed@gmail.com", "email_verified": True},
        })

    monkeypatch.setattr(google, "save_authorize_data", save_preexisting_session_data)
    _set_provider_transport(monkeypatch, google, provider_response)
    start = client.get("/auth/login", follow_redirects=False)
    query = parse_qs(urlsplit(start.headers["location"]).query)
    callback = client.get("/auth/callback", params={"state": query["state"][0], "code": "test-code"})
    assert callback.status_code == 400
    assert client.get("/auth/me").status_code == 401


@pytest.mark.parametrize(
    "params",
    [
        "[]",
        "{",
        '{"identity_provider":true}',
        '{"identity_provider":" "}',
        '{" ":"Facebook"}',
        '{"state":"configured-state"}',
        '{"redirect_uri":"https://unrelated.example.test/callback"}',
        '{"CLIENT_SECRET":"browser-visible-secret"}',
        '{"authorization_endpoint":"https://unrelated.example.test/authorize"}',
    ],
)
def test_broker_rejects_invalid_authorization_params(app, monkeypatch, params):
    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    monkeypatch.setenv("OIDC_GOOGLE_AUTHORIZATION_PARAMS", params)
    with pytest.raises(ValueError, match="OIDC_GOOGLE_AUTHORIZATION_PARAMS"):
        register_oauth(app)


def test_broker_rejects_unsupported_token_auth_method(app, monkeypatch):
    from kestrel_sovereign.endpoints.auth_oauth import register_oauth

    monkeypatch.setenv("OIDC_GOOGLE_TOKEN_AUTH_METHOD", "none")
    with pytest.raises(ValueError, match="OIDC_GOOGLE_TOKEN_AUTH_METHOD"):
        register_oauth(app)
