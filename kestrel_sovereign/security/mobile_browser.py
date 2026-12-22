"""Own the finite browser side of a Core device authorization.

Provider tokens stay inside this module. Durable device grants are issued
separately, after the host rechecks the exact approval at its SQL boundary.
"""

from __future__ import annotations

import asyncio
import json
import re
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from secrets import compare_digest
from urllib.parse import urlsplit

import httpx
from authlib.integrations.base_client import OAuthError
from authlib.integrations.starlette_client import OAuth
from authlib.oauth2.rfc7636.challenge import CODE_CHALLENGE_PATTERN
from joserfc.errors import JoseError

from .mobile_credentials import MobileCredentialPolicy, _https_url
from .mobile_scope import MobileConversationPermission, MobileSubject
from .opaque_credentials import new_opaque_credential, opaque_credential_digest


class MobileBrowserDenied(ValueError):
    """The original browser transaction no longer authorizes the request."""


class MobileBrowserUnavailable(RuntimeError):
    """The issuer or pending browser transaction capacity is unavailable."""


@dataclass(frozen=True, slots=True)
class NativeAuthorization:
    client_id: str
    redirect_uri: str
    resource: str
    scope: str
    state: str = field(repr=False)
    challenge: str = field(repr=False)

    @classmethod
    def parse(cls, fields: dict[str, str], policy: MobileCredentialPolicy, resource: str) -> NativeAuthorization:
        expected = {"response_type", "client_id", "redirect_uri", "resource", "scope", "state",
                    "code_challenge", "code_challenge_method"}
        if set(fields) != expected or (fields["response_type"], fields["client_id"],
                fields["redirect_uri"], fields["resource"], fields["code_challenge_method"]) != (
                "code", policy.client_id, policy.redirect_uri, resource, "S256"):
            raise MobileBrowserDenied("Invalid device authorization request")
        state, challenge, scope = fields["state"], fields["code_challenge"], fields["scope"]
        if (not re.fullmatch(r"[A-Za-z0-9._~-]{32,256}", state)
                or len(challenge) != 43 or CODE_CHALLENGE_PATTERN.fullmatch(challenge) is None
                or not re.fullmatch(r"[a-z: ]{1,128}", scope)):
            raise MobileBrowserDenied("Invalid device authorization request")
        return cls(policy.client_id, policy.redirect_uri, resource, scope, state, challenge)


@dataclass(frozen=True, slots=True)
class _ProviderAttempt:
    state: str = field(repr=False)
    nonce: str = field(repr=False)
    verifier: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class _Pending:
    request: NativeAuthorization | None
    provider: _ProviderAttempt
    expires_at: float


@dataclass(frozen=True, slots=True)
class BrowserApproval:
    request: NativeAuthorization | None
    subject: MobileSubject
    csrf: str = field(repr=False)
    display_email: str | None = None


@dataclass(frozen=True, slots=True)
class RenderedDeviceApproval:
    approval: BrowserApproval
    account_generation: int
    permissions: frozenset[MobileConversationPermission]


class MobileBrowser:
    """Bounded single-process consent; a restart cancels unapproved attempts.

    The browser cookie is just an opaque locator for the pending transaction.
    It does not store PKCE or identity data, authenticate resource calls, or
    confer any Console authority. Browser endpoints own cookie/Origin policy.
    """

    def __init__(self, *, installation_id: str, origin: str, provider_issuer: str,
                 metadata_url: str, provider_client: str, provider_secret: str,
                 ca: ssl.SSLContext | None = None, pending_limit: int = 64, seconds: float = 300,
                 clock: Callable[[], float] = time.monotonic) -> None:
        _https_url(origin)
        _https_url(provider_issuer)
        _https_url(metadata_url)
        if (not installation_id or not provider_client or not provider_secret
                or not 0 < pending_limit <= 256 or not 0 < seconds <= 600
                or (ca is not None and (not ca.check_hostname or ca.verify_mode != ssl.CERT_REQUIRED))):
            raise ValueError("A bounded HTTPS browser registration is required")
        if self._origin_of(metadata_url) != self._origin_of(provider_issuer):
            raise ValueError("OIDC discovery must belong to the configured provider")
        oauth = OAuth()
        self._meta_url = metadata_url
        self._verify = ca if ca is not None else True
        self._provider = oauth.register("core_mobile_identity", client_id=provider_client,
            client_secret=provider_secret,
            client_kwargs={"scope": "openid email", "code_challenge_method": "S256",
                "trust_env": False, "follow_redirects": False, "verify": self._verify, "timeout": 10.0})
        self._installation_id, self._issuer, self._client_id = installation_id, provider_issuer, provider_client
        self._redirect_uri = origin + "/mobile/oauth/provider"
        self._pending: dict[str, _Pending] = {}
        self._approvals: dict[str, tuple[float, BrowserApproval | None, bool]] = {}
        self._rendered: dict[str, RenderedDeviceApproval] = {}
        self._limit, self._seconds, self._clock = pending_limit, seconds, clock
        self._metadata_lock = asyncio.Lock()
        self._metadata_checked = False

    @staticmethod
    def _origin_of(url: str) -> str:
        parts = urlsplit(url)
        return f"{parts.scheme}://{parts.netloc}"

    async def _prepare_provider(self) -> None:
        async with self._metadata_lock:
            if self._metadata_checked:
                return
            # Authlib merges discovery values into HTTP client kwargs. Do not
            # pass through arbitrary metadata (e.g. transport or TLS options).
            async with (
                httpx.AsyncClient(trust_env=False, follow_redirects=False,
                                  verify=self._verify, timeout=10.0) as client,
                client.stream("GET", self._meta_url) as response,
            ):
                response.raise_for_status()
                body = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=4096):
                    if len(body) + len(chunk) > 65536:
                        raise MobileBrowserUnavailable("Provider discovery exceeds its budget")
                    body.extend(chunk)
            metadata = json.loads(body)
            self._install_metadata(metadata)
            self._metadata_checked = True

    def _install_metadata(self, metadata) -> None:
        if type(metadata) is not dict:
            raise MobileBrowserUnavailable("Provider discovery is unavailable")
        if metadata.get("issuer") != self._issuer:
            raise MobileBrowserUnavailable("Provider issuer is unavailable")
        allowed = {"issuer": self._issuer}
        for field_name in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
            endpoint = metadata.get(field_name)
            if not isinstance(endpoint, str):
                raise MobileBrowserUnavailable("Provider endpoint is unavailable")
            _https_url(endpoint)
            # Google's published endpoints are intentionally split between
            # accounts.google.com, oauth2.googleapis.com and www.googleapis.com.
            # For others only use endpoints at the configured issuer origin.
            google_endpoint = {
                "authorization_endpoint": "https://accounts.google.com/o/oauth2/v2/auth",
                "token_endpoint": "https://oauth2.googleapis.com/token",
                "jwks_uri": "https://www.googleapis.com/oauth2/v3/certs",
            }[field_name]
            if self._origin_of(endpoint) != self._origin_of(self._issuer) and not (
                    self._issuer == "https://accounts.google.com" and endpoint == google_endpoint):
                raise MobileBrowserUnavailable("Provider endpoint is unavailable")
            allowed[field_name] = endpoint
        algorithms = metadata.get("id_token_signing_alg_values_supported", ["RS256"])
        if algorithms != ["RS256"]:
            raise MobileBrowserUnavailable("Provider signing profile is unavailable")
        # Only Authlib's fetched key set is accepted; discovery cannot
        # substitute an inline key set for the pinned HTTPS jwks_uri.
        allowed["id_token_signing_alg_values_supported"] = algorithms
        self._provider.server_metadata.update(allowed)

    def _prune(self) -> None:
        now = self._clock()
        for digest in [key for key, item in self._pending.items() if item.expires_at <= now]:
            self._pending.pop(digest)
        for digest in [key for key, item in self._approvals.items() if item[0] <= now]:
            self._approvals.pop(digest)
            self._rendered.pop(digest, None)

    @staticmethod
    def _digest(handle: str) -> str:
        try:
            return opaque_credential_digest(handle)
        except ValueError:
            raise MobileBrowserDenied("Device authorization is unavailable") from None

    async def start(self, request: NativeAuthorization | None) -> tuple[str, str]:
        self._prune()
        device = request is not None
        pending = sum((item.request is not None) == device for item in self._pending.values())
        approving = sum(in_flight_device == device for _, _, in_flight_device in self._approvals.values())
        if pending + approving >= self._limit:
            raise MobileBrowserUnavailable("Device authorization is unavailable")
        browser = new_opaque_credential()
        path = opaque_credential_digest(browser)
        provider = _ProviderAttempt(*[new_opaque_credential() for _ in range(3)])
        self._pending[path] = _Pending(request, provider, self._clock() + self._seconds)
        try:
            await self._prepare_provider()
            target = await self._provider.create_authorization_url(
                self._redirect_uri, state=provider.state, nonce=provider.nonce,
                code_verifier=provider.verifier)
        except (ValueError, RuntimeError, OAuthError, httpx.HTTPError):
            self._pending.pop(path, None)
            raise MobileBrowserUnavailable("Provider authorization is unavailable") from None
        except BaseException:
            self._pending.pop(path, None)
            raise
        return browser, target["url"]

    async def finish_provider(self, browser: str, *, state: str, code: str) -> str:
        self._prune()
        digest = self._digest(browser)
        pending = self._pending.get(digest)
        if (pending is None or not state.isascii() or not compare_digest(state, pending.provider.state)
                or not 0 < len(code) <= 2048):
            raise MobileBrowserDenied("Device authorization is unavailable")
        # Consume before any network await. Neither duplicate callbacks nor
        # concurrent callbacks in the same browser can proceed twice.
        del self._pending[digest]
        device = pending.request is not None
        self._approvals[digest] = (pending.expires_at, None, device)  # retain the slot across provider I/O
        try:
            token = await self._provider.fetch_access_token(redirect_uri=self._redirect_uri,
                code=code, code_verifier=pending.provider.verifier)
            claims = await self._provider.parse_id_token(token, nonce=pending.provider.nonce, leeway=0,
                claims_options={"iss": {"essential": True, "values": [self._issuer]},
                                "aud": {"essential": True, "values": [self._client_id]}})
        except (ValueError, RuntimeError, JoseError, OAuthError, httpx.HTTPError):
            self._approvals.pop(digest, None)
            raise MobileBrowserDenied("Provider sign-in was not verified") from None
        except BaseException:
            self._approvals.pop(digest, None)
            raise
        subject = claims.get("sub") if claims is not None else None
        audience = claims.get("aud") if claims is not None else None
        verified_audience = ((isinstance(audience, str) and audience == self._client_id)
                             or (type(audience) is list and self._client_id in audience))
        if (not isinstance(subject, str) or not re.fullmatch(r"[!-~]{1,255}", subject)
                or not verified_audience or pending.expires_at <= self._clock()):
            self._approvals.pop(digest, None)
            raise MobileBrowserDenied("Provider sign-in was not verified")
        email = claims.get("email")
        if (claims.get("email_verified") is not True or not isinstance(email, str)
                or not re.fullmatch(r"[!-~]{1,254}", email)):
            email = None
        approval = BrowserApproval(pending.request, MobileSubject(self._installation_id, self._issuer, subject),
                                   new_opaque_credential(), email)
        self._approvals[digest] = (pending.expires_at, approval, device)
        return approval.csrf

    def approval(self, browser: str) -> BrowserApproval:
        self._prune()
        entry = self._approvals.get(self._digest(browser))
        if entry is None or entry[1] is None:
            raise MobileBrowserDenied("Device authorization is unavailable")
        return entry[1]

    def consume(self, browser: str, *, csrf: str) -> BrowserApproval:
        approval = self.approval(browser)
        if not isinstance(csrf, str) or not csrf.isascii() or not compare_digest(csrf, approval.csrf):
            raise MobileBrowserDenied("Device authorization is unavailable")
        digest = self._digest(browser)
        del self._approvals[digest]
        self._rendered.pop(digest, None)
        return approval

    def render(self, browser: str, snapshot: RenderedDeviceApproval) -> None:
        if self.approval(browser) is not snapshot.approval:
            raise MobileBrowserDenied("Device authorization changed")
        # A reload can redisplay the same transaction, but it cannot alter
        # which exact operations were shown for the original approval.
        prior = self._rendered.setdefault(self._digest(browser), snapshot)
        if prior != snapshot:
            raise MobileBrowserDenied("Device authorization changed")

    def consume_device(self, browser: str, *, csrf: str, snapshot: RenderedDeviceApproval) -> BrowserApproval:
        if self._rendered.get(self._digest(browser)) != snapshot:
            raise MobileBrowserDenied("Device authorization changed")
        return self.consume(browser, csrf=csrf)
