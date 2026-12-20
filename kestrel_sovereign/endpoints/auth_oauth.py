"""
Authentication endpoints: OpenID Connect, JWT email/password, API key info.

Provides:
- Browser-based provider sign-in with email allowlist (OAuth)
- Email/password login returning JWT tokens for API/dashboard access
- Works alongside existing API key auth

Auth priority: OAuth session → JWT Bearer → API key header
"""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from html import escape
from ipaddress import ip_address
from urllib.parse import quote, unquote_to_bytes, urlencode, urlsplit

import httpx
import httpx2
from authlib.common.errors import AuthlibBaseError
from authlib.integrations.starlette_client import OAuth
from authlib.integrations.starlette_client.apps import StarletteOAuth2App
from authlib.oidc.core import UserInfo
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from joserfc.errors import JoseError
from joserfc.jwk import KeySet
from pydantic import BaseModel, EmailStr
from starlette.datastructures import URL

from kestrel_sovereign.api_errors import api_error_response
from kestrel_sovereign.rate_limit import limiter

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])

# --- OAuth setup ---

_PROVIDER_ID_PATTERN = r"[a-z][a-z0-9_]{0,31}"
_BROWSER_AUTH_PATHS = {"/auth/login", "/auth/callback", "/auth/logout", "/auth/token"}
_PROVIDER_CALLBACK_PATH = re.compile(rf"/auth/callback/{_PROVIDER_ID_PATTERN}")
_RESERVED_AUTHORIZATION_PARAMS = frozenset({
    "authorization_endpoint",
    "client",
    "client_id",
    "client_secret",
    "code_challenge",
    "code_challenge_method",
    "code_verifier",
    "nonce",
    "redirect_uri",
    "request",
    "request_uri",
    "response_mode",
    "response_type",
    "scope",
    "state",
    "uri",
    "url",
})
_OIDC_DISCOVERY_URLS = ("issuer", "authorization_endpoint", "token_endpoint", "jwks_uri")
_OIDC_SIGNING_ALGORITHMS_FIELD = "id_token_signing_alg_values_supported"
_OIDC_DISCOVERY_FIELDS = frozenset((*_OIDC_DISCOVERY_URLS, _OIDC_SIGNING_ALGORITHMS_FIELD, "_loaded_at"))
# Reserve cookie space for the operator identity, sign-in state, and Starlette's
# Base64 encoding and signature. These limits include JSON escape characters.
_SESSION_NAME_JSON_LIMIT = 512
_SESSION_PICTURE_JSON_LIMIT = 1536

def _oauth_required() -> bool:
    """Whether OAuth is required (same env flag as server.py/host.py)."""
    return os.environ.get("KESTREL_REQUIRE_OAUTH", "").lower() in {
        "1", "true", "yes", "on"
    }


def _get_allowed_emails() -> set[str]:
    """Get the set of allowed email addresses from env.

    Accepts ``,`` or ``;`` as the separator. Cloud Run deploys via
    ``--update-env-vars ^,^...`` use ``,`` as the env-var separator,
    so commas inside any single value get misparsed as additional env
    vars (with ``@`` in the name → invalid POSIX → revision fails to
    start). Setting the secret with ``;`` avoids the collision; ``,``
    still works for local/dev configs.
    """
    raw = os.environ.get("KESTREL_ALLOWED_EMAILS", "")
    return {e.strip().lower() for e in re.split(r"[,;]", raw) if e.strip()}


def _email_authorized(email: str) -> bool:
    """Whether ``email`` may sign in — FAIL CLOSED on a missing allowlist (#1724).

    * allowlist contains ``*`` → open access (explicit opt-in).
    * allowlist non-empty → admit iff the email is listed.
    * allowlist EMPTY:
        - if OAuth is required (``KESTREL_REQUIRE_OAUTH``) → DENY. A deploy that
          forces OAuth but forgot the allowlist must not admit every Google
          account on the internet — the prior ``if allowed and ...`` short-circuit
          did exactly that. Set ``KESTREL_ALLOWED_EMAILS=*`` to intentionally
          allow any authenticated account.
        - else (OAuth not required, dev/local) → admit.
    """
    allowed = _get_allowed_emails()
    if "*" in allowed:
        return True
    if allowed:
        return email in allowed
    if _oauth_required():
        logger.error(
            "Login denied for %s: KESTREL_REQUIRE_OAUTH is set but "
            "KESTREL_ALLOWED_EMAILS is empty — failing closed. Set an allowlist "
            "(or '*' to allow any authenticated account).",
            email,
        )
        return False
    return True


def _authorization_params(setting: str) -> dict[str, str]:
    try:
        params = json.loads(os.environ.get(setting, "{}"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{setting} must be a JSON object") from exc
    if not isinstance(params, dict) or any(
        not name.strip() or not isinstance(value, str) or not value.strip()
        for name, value in params.items()
    ):
        raise ValueError(f"{setting} must be a JSON object with nonempty string keys and values")
    if _RESERVED_AUTHORIZATION_PARAMS.intersection(name.strip().lower() for name in params):
        raise ValueError(f"{setting} cannot override OAuth or OpenID Connect request parameters")
    return params


def _loopback_host(hostname: str) -> bool:
    if hostname == "localhost":
        return True
    try:
        return ip_address(hostname).is_loopback
    except ValueError:
        return False


def _require_https_url(
    value: object, field: str, *, allow_query: bool = True, allow_loopback_http: bool = False
) -> None:
    message = f"{field} must be a valid HTTPS URL"
    if not isinstance(value, str) or any(char.isspace() or char in "{}#" for char in value):
        raise ValueError(message)
    try:
        url = urlsplit(value)
        port = url.port
        # Validate with the same parser Authlib's HTTP transport uses.
        httpx2.URL(value)
    except (httpx2.InvalidURL, ValueError) as exc:
        raise ValueError(message) from exc
    loopback_http = (
        allow_loopback_http and url.scheme == "http" and url.hostname and _loopback_host(url.hostname)
    )
    if (
        (url.scheme != "https" and not loopback_http)
        or not url.hostname
        or url.username is not None
        or port == 0
        or (not allow_query and "?" in value)
    ):
        raise ValueError(message)


class _OIDCBrowserClient(StarletteOAuth2App):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._discovery_task: asyncio.Task | None = None

    async def load_server_metadata(self):
        if "_loaded_at" in self.server_metadata:
            return self.server_metadata
        task = self._discovery_task
        if task is None or task.done():
            task = self._discovery_task = asyncio.create_task(self._discover_server_metadata())
            task.add_done_callback(self._finish_discovery)
        # Everyone already waiting sees the same success or failure, even if
        # another caller disconnects or a later request starts a fresh attempt.
        return await asyncio.shield(task)

    def _finish_discovery(self, task: asyncio.Task) -> None:
        if self._discovery_task is task:
            self._discovery_task = None
        if not task.cancelled():
            # Consume the error even if every waiter disconnected.
            task.exception()

    async def _discover_server_metadata(self):
        # Authlib fills its cache before returning. Validate it without yielding
        # so no caller can observe the cached document before validation.
        try:
            metadata = await super().load_server_metadata()
            for field in _OIDC_DISCOVERY_URLS:
                _require_https_url(
                    metadata.get(field), f"OIDC discovery {field}", allow_query=field != "issuer"
                )
            if _OIDC_SIGNING_ALGORITHMS_FIELD in metadata:
                algorithms = metadata[_OIDC_SIGNING_ALGORITHMS_FIELD]
                if not isinstance(algorithms, list) or not algorithms or any(
                    not isinstance(algorithm, str) or not algorithm.strip() for algorithm in algorithms
                ):
                    raise ValueError(
                        f"OIDC discovery {_OIDC_SIGNING_ALGORITHMS_FIELD} must list signing algorithms"
                    )
            reserved = {"client_id", "client_secret", "update_token", "jwks", *self.client_kwargs}
            if reserved.intersection(metadata):
                raise ValueError("OIDC discovery cannot override local client settings or cached signing keys")
            # Authlib forwards discovery metadata into HTTP client construction.
            for field in metadata.keys() - _OIDC_DISCOVERY_FIELDS:
                del metadata[field]
        except TypeError as exc:
            # Authlib stamps the decoded discovery document as a mapping.
            self.server_metadata.clear()
            raise ValueError("OIDC discovery must return a JSON object") from exc
        except ValueError:
            self.server_metadata.clear()
            raise
        return metadata

    async def parse_id_token(self, token, nonce, claims_options=None, claims_cls=None, leeway=120):
        metadata = await self.load_server_metadata()
        claims_options = {
            **(claims_options or {}),
            "iss": {"essential": True, "values": [metadata["issuer"]]},
            "aud": {"essential": True, "values": [self.client_id]},
        }
        return await super().parse_id_token(
            token, nonce, claims_options=claims_options, claims_cls=claims_cls, leeway=leeway
        )

    async def fetch_jwk_set(self, force=False):
        jwks = await super().fetch_jwk_set(force)
        try:
            keys = jwks.get("keys") if isinstance(jwks, dict) else None
            if not isinstance(keys, list) or not keys or any(not isinstance(key, dict) for key in keys):
                raise ValueError("OIDC signing keys must be a nonempty JWK Set")
            KeySet.import_key_set(jwks)
        except (JoseError, KeyError, TypeError, ValueError) as exc:
            self.server_metadata.pop("jwks", None)
            raise ValueError("OIDC provider returned an invalid JWK Set") from exc
        return jwks

    async def fetch_access_token(self, redirect_uri=None, **kwargs):
        try:
            token = await super().fetch_access_token(redirect_uri=redirect_uri, **kwargs)
        except (OverflowError, TypeError) as exc:
            # Authlib converts provider token expiry fields into integer timestamps.
            raise ValueError("OIDC provider returned invalid token data") from exc
        id_token = token.get("id_token")
        if not isinstance(id_token, str) or not id_token.strip():
            raise ValueError("OIDC token response must include an ID token")
        for field in ("access_token", "refresh_token", "token_type"):
            if field in token:
                value = token[field]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"OIDC token response has an invalid {field}")
        if isinstance(token.get("expires_in"), (dict, list)):
            raise ValueError("OIDC token response has an invalid expiry")
        return token

    async def save_authorize_data(self, request, **kwargs):
        # Authlib's callback needs the redirect URI, PKCE verifier, and nonce.
        # The authorization URL can contain much larger broker routing parameters.
        fields = ("state", "redirect_uri", "code_verifier", "nonce")
        await super().save_authorize_data(request, **{name: kwargs[name] for name in fields if name in kwargs})


def get_sign_in_providers(app: FastAPI) -> dict:
    """Return the providers registered by the app that owns this request."""
    return getattr(app.state, "sign_in_providers", {})


def is_browser_auth_path(path: str) -> bool:
    """Match public auth routes within the owning application."""
    return path in _BROWSER_AUTH_PATHS or _PROVIDER_CALLBACK_PATH.fullmatch(path) is not None


def _application_path(request: Request, path: str) -> str:
    return quote(request.scope.get("root_path", "").rstrip("/") + path, safe="/:")


def _application_route_path(request: Request, route: str, **params) -> str:
    # request.url_for searches the outer router, which may have another mount
    # with the same route names. Resolve locally, then add this app's prefix.
    return _application_path(request, request.app.url_path_for(route, **params))


def browser_sign_in_path(request: Request) -> str:
    """Return the sign-in path for the application serving this request."""
    return _application_route_path(request, "login")


def register_oauth(app: FastAPI) -> None:
    """Load the configured OIDC clients and authorization policy for this app."""
    providers = {}
    oauth = OAuth()
    names = os.environ.get("OIDC_PROVIDERS", "").split()
    if "google" not in names and os.getenv("GOOGLE_CLIENT_ID") and os.getenv("GOOGLE_CLIENT_SECRET"):
        names.insert(0, "google")

    for provider in dict.fromkeys(names):
        if not re.fullmatch(_PROVIDER_ID_PATTERN, provider):
            raise ValueError(f"Invalid OIDC provider name: {provider!r}")
        prefix = f"OIDC_{provider.upper()}_"
        legacy_google = provider == "google" and not os.getenv(f"{prefix}METADATA_URL")
        if legacy_google:
            metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
            client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
            secret = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
        else:
            metadata_url = os.environ[f"{prefix}METADATA_URL"]
            client_id = os.environ[f"{prefix}CLIENT_ID"].strip()
            secret = os.environ[f"{prefix}CLIENT_SECRET"].strip()
        _require_https_url(metadata_url, f"{prefix}METADATA_URL")
        if not client_id or not secret:
            raise ValueError(f"Incomplete OIDC configuration for {provider}")

        raw_subjects = os.getenv(f"{prefix}SUBJECT_EMAILS")
        subjects = {} if raw_subjects is None else json.loads(raw_subjects)
        if not isinstance(subjects, dict) or any(
            not subject or not isinstance(email, str) or "@" not in email
            for subject, email in subjects.items()
        ):
            raise ValueError(f"{prefix}SUBJECT_EMAILS must map subject IDs to email addresses")
        if not subjects and (raw_subjects is not None or not legacy_google):
            raise ValueError(f"{prefix}SUBJECT_EMAILS must contain at least one subject")

        token_auth_method = os.getenv(f"{prefix}TOKEN_AUTH_METHOD", "client_secret_basic")
        if token_auth_method not in {"client_secret_basic", "client_secret_post"}:
            raise ValueError(f"{prefix}TOKEN_AUTH_METHOD must be client_secret_basic or client_secret_post")
        scopes = os.getenv(f"{prefix}SCOPES", "openid email profile").split()
        if "openid" not in scopes:
            raise ValueError(f"{prefix}SCOPES must include openid")
        if legacy_google and not subjects and "email" not in scopes:
            raise ValueError(f"{prefix}SCOPES must include email for legacy Google email-based sign-in")
        redirect_setting = f"{prefix}REDIRECT_URI"
        redirect_uri = os.getenv(
            redirect_setting, os.getenv("KESTREL_OAUTH_REDIRECT_URI") if provider == "google" else None
        )
        if redirect_uri:
            _require_https_url(redirect_uri, redirect_setting, allow_loopback_http=True)
        client = oauth.register(
            name=provider,
            client_cls=_OIDCBrowserClient,
            client_id=client_id,
            client_secret=secret,
            server_metadata_url=metadata_url,
            authorize_params=_authorization_params(f"{prefix}AUTHORIZATION_PARAMS"),
            client_kwargs={
                "scope": " ".join(scopes),
                "code_challenge_method": "S256",
                "token_endpoint_auth_method": token_auth_method,
            },
        )
        providers[provider] = {
            "client": client,
            "label": os.getenv(f"{prefix}LABEL", provider.title()),
            "subjects": subjects,
            "subject_claim": os.getenv(f"{prefix}SUBJECT_CLAIM", "sub"),
            "legacy_google": legacy_google,
            "redirect_uri": redirect_uri,
        }
    app.state.sign_in_providers = providers


def _callback_route_path(request: Request, provider: str, *, legacy_google: bool = False) -> str:
    if legacy_google:
        return request.app.url_path_for("callback")
    return request.app.url_path_for("provider_callback", provider=provider)


def _callback_uri(request: Request, provider: str, config: dict) -> str:
    if config["redirect_uri"]:
        return config["redirect_uri"]
    path = _application_path(request, _callback_route_path(request, provider, legacy_google=config["legacy_google"]))
    return str(request.url.replace(scheme=_public_request_scheme(request), path=path, query="", fragment=""))


def _canonical_login_path(request: Request, callback: URL, provider: str) -> str:
    callback_path = callback.path.rstrip("/")
    local_callbacks = [_callback_route_path(request, provider)]
    if provider == "google":
        local_callbacks.append(_callback_route_path(request, provider, legacy_google=True))
    for local_callback in local_callbacks:
        if callback_path.endswith(local_callback):
            prefix = callback_path[:-len(local_callback)]
            return prefix + request.app.url_path_for("login")
    # A custom ingress may rewrite the callback to an unrelated public path.
    return browser_sign_in_path(request)


def _public_request_scheme(request: Request) -> str:
    # Uvicorn has already applied proxy headers from its configured peers.
    # Cloud Run redirects public HTTP to HTTPS before proxying to the container.
    if os.getenv("K_SERVICE") and os.getenv("K_REVISION"):
        return "https"
    return request.url.scheme


def _on_callback_host(request: Request, callback: URL) -> bool:
    # The trusted ingress must overwrite this header with one authority.
    # Use it only to match the fixed callback, never to build a redirect URL.
    trust_forwarded = os.getenv("KESTREL_OAUTH_TRUST_FORWARDED_HOST", "").lower() in {"1", "true", "yes", "on"}
    forwarded = request.headers.getlist("x-forwarded-host") if trust_forwarded else []
    if not forwarded:
        return request.url.hostname == callback.hostname
    if len(forwarded) != 1:
        return False
    authority = forwarded[0].strip()
    if not authority or any(char.isspace() or char in "/\\?#@," for char in authority):
        return False
    try:
        external = urlsplit(f"//{authority}")
        port = external.port
        return external.hostname == callback.hostname and port != 0
    except ValueError:
        return False


@router.get("/login")
async def login(request: Request, provider: str | None = None):
    """Choose or start a configured sign-in flow."""
    providers = get_sign_in_providers(request.app)
    if not providers:
        return HTMLResponse("<h2>Sign-in is not configured</h2>", status_code=503)
    if provider is None and len(providers) > 1:
        links = "".join(
            f'<li><a href="?{urlencode({"provider": name})}">'
            f"Sign in with {escape(config['label'])}</a></li>"
            for name, config in providers.items()
        )
        return HTMLResponse(f"<h1>Sign in to Kestrel</h1><ul>{links}</ul>")
    provider = provider or next(iter(providers))
    config = providers.get(provider)
    if config is None:
        return HTMLResponse("<h2>Sign-in provider unavailable</h2>", status_code=404)
    if config["redirect_uri"]:
        callback = URL(config["redirect_uri"])
        canonical_path = _canonical_login_path(request, callback, provider)
        if (
            _public_request_scheme(request) != callback.scheme
            or not _on_callback_host(request, callback)
            or unquote_to_bytes(browser_sign_in_path(request)) != unquote_to_bytes(canonical_path)
        ):
            # Keep the authorization session on the callback's public origin and app.
            canonical_login = callback.replace(
                path=canonical_path, query=urlencode({"provider": provider}), fragment="",
            )
            return RedirectResponse(url=str(canonical_login), status_code=302)
    state = secrets.token_urlsafe(32)
    try:
        redirect = await config["client"].authorize_redirect(
            request, _callback_uri(request, provider, config), state=state
        )
    except (AuthlibBaseError, httpx.HTTPError, httpx2.HTTPError, ValueError):
        logger.warning("Unable to start OIDC sign-in for %s", provider)
        return HTMLResponse("<h2>Could not start sign-in</h2>", status_code=502)

    previous = request.session.get("oidc_attempt")
    if previous and previous["provider"] != provider:
        prior_config = providers.get(previous["provider"])
        if prior_config:
            await prior_config["client"].framework.clear_state_data(request.session, previous["state"])
    request.session["oidc_attempt"] = {"provider": provider, "state": state}
    return redirect


@router.get("/callback")
async def callback(request: Request):
    return await provider_callback(request, "google")


def _cookie_profile_claim(value: object, json_limit: int) -> str:
    if isinstance(value, str) and len(value) <= json_limit and len(json.dumps(value)) <= json_limit:
        return value
    return ""


@router.get("/callback/{provider}")
async def provider_callback(request: Request, provider: str):
    """Validate the OIDC response and apply the existing operator allowlist."""
    config = get_sign_in_providers(request.app).get(provider)
    if config is None:
        return HTMLResponse("<h2>Sign-in provider unavailable</h2>", status_code=404)
    client = config["client"]
    try:
        token = await client.authorize_access_token(request)
        userinfo = token.get("userinfo")
        if not isinstance(userinfo, UserInfo):
            raise ValueError("OIDC sign-in did not return validated ID token claims")
    except (AuthlibBaseError, JoseError, httpx.HTTPError, httpx2.HTTPError, ValueError):
        logger.warning("OIDC sign-in failed for %s", provider)
        return HTMLResponse("<h2>Could not complete sign-in</h2>", status_code=400)

    subject = userinfo.get(config["subject_claim"])
    email = config["subjects"].get(subject) if isinstance(subject, str) else None
    if config["legacy_google"] and not config["subjects"] and userinfo.get("email_verified") is True:
        email = userinfo.get("email")
    if not isinstance(email, str) or not email or not _email_authorized(email.lower()):
        return HTMLResponse(
            f'<h2>Access denied</h2><p><a href="{escape(browser_sign_in_path(request))}">Try a different account</a></p>',
            status_code=403,
        )

    request.session.pop("oidc_attempt", None)
    request.session["user_email"] = email.lower()
    request.session["user_name"] = _cookie_profile_claim(userinfo.get("name"), _SESSION_NAME_JSON_LIMIT)
    request.session["user_picture"] = _cookie_profile_claim(userinfo.get("picture"), _SESSION_PICTURE_JSON_LIMIT)
    return RedirectResponse(url=_application_path(request, "/"), status_code=302)


@router.get("/logout")
async def logout(request: Request):
    """Clear session and redirect to login."""
    email = request.session.get("user_email", "unknown")
    request.session.clear()
    logger.info(f"OAuth logout: {email}")
    return RedirectResponse(url=browser_sign_in_path(request), status_code=302)


@router.get("/me")
async def me(request: Request):
    """Return current authenticated user info (from session or JWT)."""
    # Check session first
    email = request.session.get("user_email")
    if email:
        return {
            "email": email,
            "name": request.session.get("user_name", ""),
            "picture": request.session.get("user_picture", ""),
            "auth_method": "oauth",
        }

    # Check JWT Bearer token
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[7:]
        payload = _verify_jwt(token)
        if payload:
            return {
                "email": payload["sub"],
                "name": payload.get("name", ""),
                "picture": "",
                "auth_method": "jwt",
            }

    return api_error_response(
        status_code=401,
        code="authentication_required",
        message="Not authenticated",
    )


# --- JWT Email/Password Auth ---

def _get_jwt_secret() -> str:
    """Get the JWT signing secret.

    Prefers a dedicated ``JWT_SECRET_KEY``/``KESTREL_SESSION_SECRET``. When only
    ``KESTREL_API_KEY`` is available we DERIVE a distinct signing key from it via
    HMAC rather than using the API key verbatim (#1724): previously the JWT
    signing secret and the universal-password API key were the SAME value, so
    leaking/guessing one yielded both authentication AND the ability to forge
    arbitrary JWTs. Deriving decouples them — the signing key is no longer the
    API key — and we warn loudly so operators set a dedicated secret.
    """
    secret = os.environ.get("JWT_SECRET_KEY") or os.environ.get("KESTREL_SESSION_SECRET")
    if secret:
        return secret
    api_key = os.environ.get("KESTREL_API_KEY")
    if api_key:
        logger.warning(
            "No JWT_SECRET_KEY/KESTREL_SESSION_SECRET set; deriving the JWT "
            "signing key from KESTREL_API_KEY. Set a dedicated JWT_SECRET_KEY "
            "to fully separate token signing from the API key."
        )
        return hmac.new(
            api_key.encode("utf-8"), b"kestrel-jwt-signing-v1", hashlib.sha256
        ).hexdigest()
    raise RuntimeError("No JWT_SECRET_KEY, KESTREL_SESSION_SECRET, or KESTREL_API_KEY set")


def _create_jwt(email: str, name: str = "", expires_hours: int = 24) -> str:
    """Create a signed JWT token."""
    import jwt
    secret = _get_jwt_secret()
    payload = {
        "sub": email,
        "name": name,
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) + timedelta(hours=expires_hours),
    }
    return jwt.encode(payload, secret, algorithm="HS256")


def _verify_jwt(token: str) -> dict | None:
    """Verify and decode a JWT token. Returns payload or None."""
    import jwt
    try:
        secret = _get_jwt_secret()
        return jwt.decode(token, secret, algorithms=["HS256"])
    except (jwt.ExpiredSignatureError, jwt.InvalidTokenError):
        return None


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


@router.post("/token")
@limiter.limit("5/minute")
async def login_token(request: Request, body: LoginRequest):
    """Authenticate via email/password and return a JWT token.

    Password is verified against KESTREL_USER_PASSWORDS env var,
    which is a comma-separated list of email:password pairs.
    Falls back to checking the KESTREL_API_KEY as a universal password.

    Rate-limited (#1724): this is the only password-accepting POST and it accepts
    the KESTREL_API_KEY as a universal password, so it must be throttled against
    brute force. Authorization fails CLOSED on a missing allowlist via
    ``_email_authorized``.
    """
    email = body.email.lower()

    if not _email_authorized(email):
        return api_error_response(
            status_code=403,
            code="email_not_authorized",
            message="Email not authorized",
        )

    # Check user-specific passwords: "email1:pass1,email2:pass2"
    user_passwords = os.environ.get("KESTREL_USER_PASSWORDS", "")
    authenticated = False

    if user_passwords:
        for pair in user_passwords.split(","):
            pair = pair.strip()
            if ":" in pair:
                stored_email, stored_pass = pair.split(":", 1)
                if stored_email.strip().lower() == email and secrets.compare_digest(stored_pass.strip(), body.password):
                    authenticated = True
                    break

    # Fallback: KESTREL_API_KEY as universal password (for dev/staging)
    if not authenticated:
        api_key = os.environ.get("KESTREL_API_KEY", "")
        if api_key and secrets.compare_digest(api_key, body.password):
            authenticated = True

    if not authenticated:
        return api_error_response(
            status_code=401,
            code="invalid_credentials",
            message="Invalid credentials",
        )

    token = _create_jwt(email)
    logger.info(f"JWT login: {email}")
    return {"access_token": token, "token_type": "bearer", "email": email}


@router.get("/verify")
async def verify_token(request: Request):
    """Verify a JWT token from the Authorization header."""
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return api_error_response(
            status_code=401,
            code="bearer_token_required",
            message="No bearer token",
        )

    payload = _verify_jwt(auth_header[7:])
    if not payload:
        return api_error_response(
            status_code=401,
            code="invalid_or_expired_token",
            message="Invalid or expired token",
        )

    return {"valid": True, "email": payload["sub"], "name": payload.get("name", "")}
