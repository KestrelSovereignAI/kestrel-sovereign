"""Host-owned browser account identity common to web and device access.

Identity admission is not conversation access or Sovereign authority. The
per-operation policy, transport credential, and current resource still have
to be checked at the caller's boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .mobile_scope import MobileSubject
from .mobile_session_store import MobileSessionStore


class BrowserAccountTier(StrEnum):
    OWNER = "owner"
    INVITED = "invited"


@dataclass(frozen=True, slots=True)
class BrowserAccountAdmission:
    subject: MobileSubject
    tier: BrowserAccountTier
    generation: int


class SharedAccountPolicy:
    """Durably bind verified subjects, never email, to a host-managed tier.

    Only trusted host configuration may reconcile this registry. Neither
    client can assign a tier or use an omitted/disabled record as a grant.
    A disabled or reclassified account invalidates an earlier admission.
    """

    def __init__(self, store: MobileSessionStore, *, provider_issuer: str) -> None:
        if not provider_issuer:
            raise ValueError("An explicit browser identity issuer is required")
        self._store, self._issuer = store, provider_issuer

    async def initialize(self) -> None:
        async with self._store._transaction():
            await self._store._db.execute("""CREATE TABLE IF NOT EXISTS core_browser_accounts (
                issuer TEXT NOT NULL, subject TEXT NOT NULL,
                tier TEXT NOT NULL CHECK (tier IN ('owner', 'invited')),
                enabled BOOLEAN NOT NULL,
                generation BIGINT NOT NULL CHECK (generation > 0),
                PRIMARY KEY (issuer, subject)
            )""")

    async def reconcile(self, entries: dict[str, BrowserAccountTier]) -> None:
        """Apply the original operator registry without accepting legacy email."""
        if (sum(tier is BrowserAccountTier.OWNER for tier in entries.values()) != 1
                or any(type(tier) is not BrowserAccountTier or not isinstance(name, str)
                       or not name.isascii() or not 0 < len(name) <= 255
                       or any(ord(c) < 33 or ord(c) == 127 for c in name)
                       for name, tier in entries.items())):
            raise ValueError("Explicit browser policy requires one owner and verified subject identifiers")
        async with self._store._transaction():
            db = self._store._db
            rows = await db.fetch_all("SELECT issuer, subject, tier, enabled FROM core_browser_accounts")
            remaining = dict(entries)
            for issuer, subject, old_tier, enabled in rows:
                tier = remaining.pop(subject, None) if issuer == self._issuer else None
                if enabled and tier is None:
                    await db.execute("""UPDATE core_browser_accounts SET enabled = FALSE, generation = generation + 1
                        WHERE issuer = ? AND subject = ?""", (issuer, subject))
                elif tier is not None and (not enabled or tier.value != old_tier):
                    await db.execute("""UPDATE core_browser_accounts SET enabled = TRUE, tier = ?, generation = generation + 1
                        WHERE issuer = ? AND subject = ?""", (tier.value, issuer, subject))
            for subject, tier in remaining.items():
                await db.execute("""INSERT INTO core_browser_accounts (issuer, subject, tier, enabled, generation)
                    VALUES (?, ?, ?, TRUE, 1)""", (self._issuer, subject, tier.value))

    async def resolve(self, subject: MobileSubject) -> BrowserAccountAdmission | None:
        """Resolve an identity already verified by the configured provider."""
        async with self._store._transaction():
            return await self._resolve(subject)

    async def _resolve(self, subject: MobileSubject) -> BrowserAccountAdmission | None:
        if subject.installation_id != self._store.installation_id or subject.issuer != self._issuer:
            return None
        row = await self._store._db.fetch_one("""SELECT tier, generation FROM core_browser_accounts
            WHERE issuer = ? AND subject = ? AND enabled""", (subject.issuer, subject.subject))
        return None if row is None else BrowserAccountAdmission(
            subject, BrowserAccountTier(row[0]), row[1])
