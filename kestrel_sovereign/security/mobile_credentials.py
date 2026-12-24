"""Opaque mobile credential custody, behind the future browser boundary (#4639).

This is the SQL side of the authorization server. It has no routes and cannot
authenticate a browser. Only the host's verified consent controller may issue
a code. No console, MCP, or operator credential is consumed here.
"""

from __future__ import annotations

import hmac
import re
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import SplitResult, urlsplit

from authlib.oauth2.rfc7636.challenge import (
    CODE_VERIFIER_PATTERN,
    create_s256_code_challenge,
)

from kestrel_sovereign.storage.db.interface import Row

from .mobile_scope import (
    MobileContinuationScope,
    MobileConversationPermission,
    MobileGrantAuthority,
    MobileSubject,
)
from .mobile_session_store import MobileSessionStore, MobileSessionUnavailable
from .opaque_credentials import new_opaque_credential, opaque_credential_digest
from .shared_account_policy import SharedAccountPolicy


class MobileCredentialLimit(RuntimeError):
    """The host refuses new durable authority when its configured quota is full."""


def _https_url(value: str) -> SplitResult:
    if (not value.isascii() or any(ord(char) <= 32 or ord(char) == 127 for char in value)
            or any(char in value for char in ";,'\"<>")):
        raise ValueError("An exact HTTPS URL is required")
    parts = urlsplit(value)
    if (not value.startswith("https://") or not parts.hostname or parts.username is not None
            or parts.password is not None or parts.port == 0 or "?" in value or "#" in value
            or "\\" in value):
        raise ValueError("An exact HTTPS URL is required")
    return parts


@dataclass(frozen=True, slots=True)
class MobileCredentialPolicy:
    """One explicit native client registration and bounded host-owned lifetimes."""

    client_id: str
    redirect_uri: str
    provider_issuer: str
    code_seconds: int = 90
    access_seconds: int = 300
    refresh_idle_seconds: int = 604800
    grant_seconds: int = 2592000
    max_grants: int = 256
    max_rotations: int = 2048

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-zA-Z0-9._-]{1,120}", self.client_id):
            raise ValueError("An explicit public mobile client identity is required")
        _https_url(self.provider_issuer)
        if not _https_url(self.redirect_uri).path:
            raise ValueError("An exact HTTPS app callback and provider issuer are required")
        for value, limit in (
            (self.code_seconds, 600), (self.access_seconds, 600),
            (self.grant_seconds, 2592000), (self.refresh_idle_seconds, self.grant_seconds),
            (self.max_grants, 2048), (self.max_rotations, 4096),
        ):
            if type(value) is not int or not 0 < value <= limit:
                raise ValueError("A bounded mobile credential policy is required")
        if self.access_seconds > self.refresh_idle_seconds:
            raise ValueError("Mobile refresh lifetime must cover access lifetime")


@dataclass(frozen=True, slots=True)
class MobileApprovedConsent:
    """Exact approved native request; populated exclusively by the host."""

    issuer: str
    resource: str
    client_id: str
    redirect_uri: str
    subject: MobileSubject
    permissions: frozenset[MobileConversationPermission]
    s256_challenge: str = field(repr=False)
    account_generation: int | None = None


@dataclass(frozen=True, slots=True)
class MobileTokenPair:
    access_token: str = field(repr=False)
    refresh_token: str = field(repr=False)
    expires_in: int


class MobileCredentialStore:
    """Serialize exchange/rotation/withdrawal with the original effect store."""

    def __init__(self, sessions: MobileSessionStore, policy: MobileCredentialPolicy, *,
                 accounts: SharedAccountPolicy | None = None):
        if _https_url(sessions.origin).path or not isinstance(policy, MobileCredentialPolicy):
            raise ValueError("The mobile issuer requires the configured HTTPS origin and client")
        self._sessions, self._policy = sessions, policy
        self._accounts = accounts
        self._db = sessions._db
        self.issuer = sessions.origin + "/mobile/oauth"
        self.resource = sessions.origin + "/api/mobile"

    async def initialize(self) -> None:
        await self._sessions.initialize()
        async with self._sessions._transaction():
            await self._db.execute("""CREATE TABLE IF NOT EXISTS mobile_oauth_registration (
                grant_id TEXT PRIMARY KEY REFERENCES mobile_grants (grant_id) ON DELETE CASCADE,
                issuer TEXT NOT NULL, resource TEXT NOT NULL, client_id TEXT NOT NULL, redirect_uri TEXT NOT NULL,
                pending_until BIGINT, rotations BIGINT NOT NULL DEFAULT 0 CHECK (rotations >= 0),
                account_generation BIGINT
            )""")
            await self._db.execute("""CREATE TABLE IF NOT EXISTS mobile_oauth_credentials (
                digest TEXT PRIMARY KEY,
                kind TEXT NOT NULL CHECK (kind IN ('code', 'access', 'refresh')),
                grant_id TEXT NOT NULL REFERENCES mobile_oauth_registration (grant_id) ON DELETE CASCADE,
                expires_at BIGINT NOT NULL, challenge TEXT, spent BOOLEAN NOT NULL DEFAULT FALSE
            )""")
            await self._db.execute("""CREATE INDEX IF NOT EXISTS mobile_oauth_credentials_grant
                ON mobile_oauth_credentials (grant_id)""")

    def _accepts(self, client_id: str, resource: str) -> bool:
        return client_id == self._policy.client_id and resource == self.resource

    def _registration(self) -> tuple[str, str, str, str, str]:
        p = self._policy
        return self.issuer, self.resource, p.client_id, p.redirect_uri, p.provider_issuer

    async def _put(self, grant_id: str, kind: Literal["code", "access", "refresh"],
                   expires_at: int, challenge: str | None = None) -> str:
        secret = new_opaque_credential()
        await self._db.execute("""INSERT INTO mobile_oauth_credentials
            (digest, kind, grant_id, expires_at, challenge) VALUES (?, ?, ?, ?, ?)""",
            (opaque_credential_digest(secret), kind, grant_id, expires_at, challenge))
        return secret

    async def _prune(self, now: int) -> None:
        # Keep spent refresh digests until their entire family expires so stale
        # replay can't heal a family. Access tokens need no such tombstone.
        expired = """SELECT r.grant_id FROM mobile_oauth_registration r JOIN mobile_grants g
            ON g.grant_id = r.grant_id WHERE g.expires_at <= ? OR r.pending_until <= ? OR g.revoked"""
        await self._db.execute("""DELETE FROM mobile_oauth_credentials
            WHERE (kind = 'access' AND expires_at <= ?) OR grant_id IN (""" + expired + ")",
            (now, now, now))
        await self._db.execute(
            "DELETE FROM mobile_grant_permissions WHERE grant_id IN (" + expired + ")", (now, now))
        await self._db.execute("""DELETE FROM mobile_grants WHERE grant_id IN (""" + expired + ")", (now, now))

    async def issue_code(self, approved: MobileApprovedConsent) -> str:
        """Trusted consent only; commit approval and its exact code together."""
        registration = (approved.issuer, approved.resource, approved.client_id,
                        approved.redirect_uri, approved.subject.issuer)
        if registration != self._registration() or not re.fullmatch(r"[A-Za-z0-9_-]{43}", approved.s256_challenge):
            raise MobileSessionUnavailable("Mobile session unavailable")
        async with self._sessions._transaction():
            now = self._sessions._clock()
            await self._prune(now)
            count = await self._db.fetch_one("SELECT COUNT(*) FROM mobile_oauth_registration")
            account_count = await self._db.fetch_one("""SELECT COUNT(*) FROM mobile_grants g
                JOIN mobile_oauth_registration r ON r.grant_id = g.grant_id
                WHERE g.issuer = ? AND g.subject = ?""", (approved.subject.issuer, approved.subject.subject))
            # One enrolled account must not exhaust the shared host quota.
            if count[0] < self._policy.max_grants and account_count[0] < min(4, self._policy.max_grants):
                grant_id = new_opaque_credential()  # stable internal ID; never accepted as a bearer
                expires = now + self._policy.code_seconds
                await self._sessions._record_approved_grant(MobileGrantAuthority(
                    grant_id, 1, approved.subject, approved.permissions, now + self._policy.grant_seconds,
                ))
                if not await self._account_current(approved.subject, approved.account_generation):
                    raise MobileSessionUnavailable("Mobile session unavailable")
                await self._db.execute("""INSERT INTO mobile_oauth_registration
                    (grant_id, issuer, resource, client_id, redirect_uri, pending_until, account_generation)
                    VALUES (?, ?, ?, ?, ?, ?, ?)""", (grant_id, *registration[:4], expires, approved.account_generation))
                return await self._put(grant_id, "code", expires, approved.s256_challenge)
        raise MobileCredentialLimit("Mobile grant quota reached")

    async def _lookup(self, digest: str, kind: str) -> Row | None:
        return await self._db.fetch_one("""SELECT c.grant_id, c.expires_at, c.challenge, c.spent,
            g.issuer, g.subject, g.generation, g.expires_at, g.revoked, r.pending_until, r.rotations, r.account_generation
            FROM mobile_oauth_credentials c JOIN mobile_grants g ON c.grant_id = g.grant_id
            JOIN mobile_oauth_registration r ON r.grant_id = g.grant_id
            WHERE c.digest = ? AND c.kind = ?
            AND r.issuer = ? AND r.resource = ? AND r.client_id = ? AND r.redirect_uri = ? AND g.issuer = ?""",
            (digest, kind, *self._registration()))

    @staticmethod
    def _digest(credential: str) -> str | None:
        try:
            return opaque_credential_digest(credential)
        except ValueError:
            return None

    @staticmethod
    def _usable(row: Row, now: int) -> bool:
        return not row[8] and now < min(row[1], row[7])

    async def _account_current(self, subject: MobileSubject, generation: int | None) -> bool:
        if self._accounts is None:
            return generation is None
        account = await self._accounts._resolve(subject)
        return account is not None and type(generation) is int and account.generation == generation

    def _subject(self, row: Row) -> MobileSubject:
        return MobileSubject(self._sessions.installation_id, row[4], row[5])

    async def _permission_counts(self, row: Row) -> tuple[int, int]:
        subject = MobileSubject(self._sessions.installation_id, row[4], row[5])
        return await self._sessions._permission_counts(row[0], subject)

    async def _mint(self, row: Row, now: int) -> MobileTokenPair:
        access_expires = min(now + self._policy.access_seconds, row[7])
        refresh_expires = min(now + self._policy.refresh_idle_seconds, row[7])
        access = await self._put(row[0], "access", access_expires)
        refresh = await self._put(row[0], "refresh", refresh_expires)
        return MobileTokenPair(access, refresh, access_expires - now)

    async def exchange_code(self, code: str, *, client_id: str, resource: str,
                            redirect_uri: str, verifier: str) -> MobileTokenPair | None:
        digest = self._digest(code)
        if (digest is None or not self._accepts(client_id, resource) or redirect_uri != self._policy.redirect_uri
                or not isinstance(verifier, str) or CODE_VERIFIER_PATTERN.fullmatch(verifier) is None):
            return None
        async with self._sessions._transaction():
            now = self._sessions._clock()
            row = await self._lookup(digest, "code")
            if (row is None or not self._usable(row, now) or row[9] is None or row[9] <= now
                    or not hmac.compare_digest(create_s256_code_challenge(verifier), row[2])):
                return None
            requested, permitted = await self._permission_counts(row)
            if requested == 0 or permitted != requested or not await self._account_current(self._subject(row), row[11]):
                return None
            await self._db.execute("DELETE FROM mobile_oauth_credentials WHERE digest = ?", (digest,))
            await self._db.execute("UPDATE mobile_oauth_registration SET pending_until = NULL WHERE grant_id = ?", (row[0],))
            return await self._mint(row, now)

    async def rotate(self, refresh: str, *, client_id: str, resource: str) -> MobileTokenPair | None:
        digest = self._digest(refresh)
        if digest is None or not self._accepts(client_id, resource):
            return None
        async with self._sessions._transaction():
            now = self._sessions._clock()
            row = await self._lookup(digest, "refresh")
            if row is None or row[9] is not None or row[8] or row[7] <= now:
                return None
            if not await self._account_current(self._subject(row), row[11]):
                return None
            if row[3] or row[10] >= self._policy.max_rotations:
                await self._sessions._revoke(row[0])
                return None
            if not self._usable(row, now) or (await self._permission_counts(row))[1] == 0:
                return None
            await self._db.execute("UPDATE mobile_oauth_credentials SET spent = TRUE WHERE digest = ?", (digest,))
            await self._db.execute("UPDATE mobile_oauth_registration SET rotations = rotations + 1 WHERE grant_id = ?", (row[0],))
            return await self._mint(row, now)

    async def revoke(self, token: str, *, client_id: str, resource: str) -> str | None:
        digest = self._digest(token)
        if digest is None or not self._accepts(client_id, resource):
            return None
        async with self._sessions._transaction():
            row = await self._lookup(digest, "access")
            if row is None:
                row = await self._lookup(digest, "refresh")
            if row is not None and row[9] is None:
                await self._sessions._revoke(row[0])
                return row[0]
        return None

    async def authorize_access(self, token: str, permission: MobileConversationPermission) -> MobileContinuationScope | None:
        """Resolve current scope from this host's access credential only."""
        digest = self._digest(token)
        if digest is None:
            return None
        async with self._sessions._transaction():
            row = await self._lookup(digest, "access")
            if row is None or row[9] is not None or not self._usable(row, self._sessions._clock()):
                return None
            subject = self._subject(row)
            if not await self._account_current(subject, row[11]):
                return None
            return await self._sessions._check(row[0], row[6], subject, permission,
                credential_expires_at=row[1], account_generation=row[11])
