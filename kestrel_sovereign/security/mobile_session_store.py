"""Durable, private session and authorization fences for Core mobile (#4639).

Not a credential issuer or an HTTP surface. Provisioning and grant installation
are trusted host operations; a browser or bearer may not call them. The
owner lane can share the canonical database's commit domain. Invited rows
remain separately partitioned and encrypted with a host-owned cipher.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID

from kestrel_sdk.security.aead import AEADCipher

from kestrel_sovereign.execution_custody import is_execution_control_error
from kestrel_sovereign.storage.db.interface import (
    DatabaseBackend,
    Row,
    TransactionError,
)

from .mobile_scope import (
    MobileContinuationScope,
    MobileConversationOperation,
    MobileConversationPermission,
    MobileGrantAuthority,
    MobileSessionAuthority,
    MobileSubject,
    permits_mobile_conversation,
)


class MobileAuthorityUnavailable(RuntimeError):
    """The original installation's top-level durable authority is unavailable."""


class MobileSessionUnavailable(LookupError):
    """No authorized existing session at this effect boundary."""


MobileMessageRole = Literal["user", "assistant"]


@dataclass(frozen=True, slots=True)
class MobileSessionMessage:
    sequence: int
    role: MobileMessageRole
    text: str = field(repr=False)


class MobileSessionStore:
    """Keep original-host scope and transcript writes in the same SQL commit.

    Every mutable authority and protected effect takes the installation's row
    lock on PostgreSQL, or uses the SQLite backend's top-level writer lock.
    No network delivery, provider work, or callbacks run under that lock.
    """

    def __init__(self, backend: DatabaseBackend, installation_id: str, origin: str, *,
                 cipher: AEADCipher, canonical_agent: str | None = None,
                 require_custody: Callable[[], None] | None = None,
                 on_revoked: Callable[[str], None] | None = None,
                 clock: Callable[[], int] = lambda: int(time.time())):
        if not installation_id or not origin or backend.backend_type not in {"sqlite", "postgres"}:
            raise ValueError("Original mobile installation, origin and native SQL backend required")
        self._db, self._cipher, self._clock = backend, cipher, clock
        self._installation = (installation_id, origin)
        self.canonical_agent = canonical_agent
        self._require_custody = require_custody
        self._on_revoked = on_revoked

    @property
    def installation_id(self) -> str:
        return self._installation[0]

    @property
    def origin(self) -> str:
        return self._installation[1]

    def _require_top_level(self) -> None:
        if self._db.owns_open_transaction is not False:
            raise MobileAuthorityUnavailable("Mobile authority requires a top-level SQL commit")

    async def initialize(self) -> None:
        """Open an empty or matching store, never rebind a populated one."""
        async with self._commit():
            await self._db.execute("""CREATE TABLE IF NOT EXISTS mobile_installation (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                installation_id TEXT NOT NULL, origin TEXT NOT NULL, canonical_agent TEXT NOT NULL
            )""")
            await self._db.execute("""INSERT INTO mobile_installation VALUES (1, ?, ?, ?)
                ON CONFLICT (singleton) DO NOTHING""", (*self._installation, self.canonical_agent or ""))
            await self._lock_installation()
            await self._db.execute("""CREATE TABLE IF NOT EXISTS mobile_sessions (
                agent_id TEXT NOT NULL, session_id TEXT NOT NULL,
                issuer TEXT NOT NULL, subject TEXT NOT NULL,
                generation BIGINT NOT NULL CHECK (generation > 0),
                can_read BOOLEAN NOT NULL, can_continue BOOLEAN NOT NULL,
                read_revision BIGINT NOT NULL DEFAULT 1,
                continue_revision BIGINT NOT NULL DEFAULT 1,
                PRIMARY KEY (agent_id, session_id)
            )""")
            await self._db.execute("""CREATE TABLE IF NOT EXISTS mobile_grants (
                grant_id TEXT PRIMARY KEY, issuer TEXT NOT NULL, subject TEXT NOT NULL,
                generation BIGINT NOT NULL CHECK (generation > 0),
                expires_at BIGINT NOT NULL, revoked BOOLEAN NOT NULL DEFAULT FALSE
            )""")
            await self._db.execute("""CREATE TABLE IF NOT EXISTS mobile_grant_permissions (
                grant_id TEXT NOT NULL REFERENCES mobile_grants (grant_id),
                agent_id TEXT NOT NULL, session_id TEXT NOT NULL,
                operation TEXT NOT NULL CHECK (operation IN ('read', 'continue')),
                policy_revision BIGINT NOT NULL CHECK (policy_revision > 0),
                PRIMARY KEY (grant_id, agent_id, session_id, operation)
            )""")
            await self._db.execute("""CREATE TABLE IF NOT EXISTS mobile_transcript (
                agent_id TEXT NOT NULL, session_id TEXT NOT NULL,
                sequence BIGINT NOT NULL CHECK (sequence > 0),
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')), ciphertext TEXT NOT NULL,
                PRIMARY KEY (agent_id, session_id, sequence),
                FOREIGN KEY (agent_id, session_id) REFERENCES mobile_sessions (agent_id, session_id)
            )""")

    async def _lock_installation(self) -> None:
        # A row lock, not an ownership lookup from incoming host/forwarded headers.
        lock = " FOR UPDATE" if self._db.backend_type == "postgres" else ""
        row = await self._db.fetch_one(
            "SELECT installation_id, origin, canonical_agent FROM mobile_installation WHERE singleton = 1" + lock,
        )
        if row is None or tuple(row) != (*self._installation, self.canonical_agent or ""):
            raise MobileAuthorityUnavailable("Mobile store is not bound to the selected installation")

    @asynccontextmanager
    async def _commit(self) -> AsyncIterator[None]:
        self._require_top_level()
        try:
            async with self._db.transaction():
                if self._require_custody is not None:
                    self._require_custody()
                yield
                if self._require_custody is not None:
                    self._require_custody()
        except TransactionError as error:
            # Native backends wrap the body error after rollback. Keep all
            # actual storage/commit/retirement failures on the failure path.
            if (type(error) is TransactionError and not is_execution_control_error(error)
                    and type(error.__cause__) in (MobileAuthorityUnavailable, MobileSessionUnavailable)):
                raise error.__cause__ from None
            raise

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[None]:
        async with self._commit():
            await self._lock_installation()
            yield

    def _local_subject(self, subject: MobileSubject) -> bool:
        return subject.installation_id == self._installation[0] and bool(subject.issuer and subject.subject)

    @staticmethod
    def _target(agent_id: str, session_id: UUID) -> tuple[str, str]:
        if not agent_id or type(session_id) is not UUID:
            raise MobileSessionUnavailable("Mobile session unavailable")
        return agent_id, str(session_id)

    async def provision(self, subject: MobileSubject, agent_id: str, session_id: UUID, *,
                        read: bool, continue_: bool) -> None:
        """Insert a new canonical session; never take over an existing ID."""
        if not self._local_subject(subject):
            raise ValueError("Original host account required")
        target = self._target(agent_id, session_id)
        async with self._transaction():
            inserted = await self._db.fetch_one("""INSERT INTO mobile_sessions
                (agent_id, session_id, issuer, subject, generation, can_read, can_continue)
                VALUES (?, ?, ?, ?, 1, ?, ?)
                ON CONFLICT (agent_id, session_id) DO NOTHING RETURNING generation""",
                (*target, subject.issuer, subject.subject, read, continue_))
            if inserted is None:
                raise MobileSessionUnavailable("Mobile session unavailable")

    async def set_access(self, subject: MobileSubject, agent_id: str, session_id: UUID, *,
                         read: bool, continue_: bool) -> None:
        """Trusted host policy change; old in-flight scopes can never revive.

        A changed operation's policy revision also stops old grants from
        reacquiring that one permission if the operator later restores it.
        """
        target = self._target(agent_id, session_id)
        async with self._transaction():
            if not self._local_subject(subject):
                raise MobileSessionUnavailable("Mobile session unavailable")
            await self._set_access(subject, target, read, continue_)

    async def _set_access(self, subject: MobileSubject, target: tuple[str, str],
                          read: bool, continue_: bool) -> None:
        updated = await self._db.fetch_one("""
            UPDATE mobile_sessions SET generation = generation + 1, can_read = ?, can_continue = ?,
                read_revision = read_revision + CASE WHEN can_read = ? THEN 0 ELSE 1 END,
                continue_revision = continue_revision + CASE WHEN can_continue = ? THEN 0 ELSE 1 END
            WHERE agent_id = ? AND session_id = ? AND issuer = ? AND subject = ? RETURNING generation""",
            (read, continue_, read, continue_, *target, subject.issuer, subject.subject))
        if updated is None:
            raise MobileSessionUnavailable("Mobile session unavailable")

    async def reconcile_policy(self, entries: dict[tuple[str, UUID], tuple[MobileSubject, bool, bool]]) -> None:
        """Apply the host-owned manifest without reassigning an existing session."""
        async with self._transaction():
            rows = await self._db.fetch_all("SELECT agent_id, session_id, issuer, subject, can_read, can_continue FROM mobile_sessions")
            existing = set()
            for agent, raw_session, issuer, sub, can_read, can_continue in rows:
                target = (agent, UUID(raw_session))
                existing.add(target)
                subject = MobileSubject(self.installation_id, issuer, sub)
                desired, read, send = entries.get(target, (subject, False, False))
                if desired != subject:
                    raise MobileSessionUnavailable("Cannot reassign an existing mobile session")
                if (can_read, can_continue) != (read, send):
                    await self._set_access(subject, (agent, raw_session), read, send)
            for (agent, session), (subject, read, send) in entries.items():
                if (agent, session) not in existing:
                    if not self._local_subject(subject):
                        raise MobileSessionUnavailable("Original mobile installation required")
                    await self._db.execute("""INSERT INTO mobile_sessions
                        (agent_id, session_id, issuer, subject, generation, can_read, can_continue)
                        VALUES (?, ?, ?, ?, 1, ?, ?)""",
                        (agent, str(session), subject.issuer, subject.subject, read, send))

    async def _session(self, target: tuple[str, str]) -> Row | None:
        return await self._db.fetch_one("""SELECT issuer, subject, generation, can_read, can_continue,
            read_revision, continue_revision
            FROM mobile_sessions WHERE agent_id = ? AND session_id = ?""", target)

    async def require_existing_canonical(self, permission: MobileConversationPermission) -> None:
        """Only call under the canonical database's already-owned transaction."""
        if (self.canonical_agent is None or self._db.owns_open_transaction is not True
                or self.canonical_agent != permission.agent_id):
            raise MobileSessionUnavailable("Mobile session unavailable")
        if await self._db.fetch_one("""SELECT 1 FROM conversation_history WHERE agent_id = ?
            AND session_id = ? AND deleted_at IS NULL AND archived_at IS NULL LIMIT 1""",
            self._target(permission.agent_id, permission.session_id)) is None:
            raise MobileSessionUnavailable("Mobile session unavailable")

    @staticmethod
    def _policy_revision(row: Row | None, subject: MobileSubject,
                         operation: MobileConversationOperation) -> int | None:
        if row is None or (row[0], row[1]) != (subject.issuer, subject.subject):
            return None
        if operation is MobileConversationOperation.READ and row[3] in (True, 1):
            return row[5]
        if operation is MobileConversationOperation.CONTINUE and row[4] in (True, 1):
            return row[6]
        return None

    async def _permission_counts(self, grant_id: str, subject: MobileSubject) -> tuple[int, int]:
        rows = await self._db.fetch_all("""SELECT s.issuer, s.subject, s.generation,
            s.can_read, s.can_continue, s.read_revision, s.continue_revision, p.operation, p.policy_revision
            FROM mobile_grant_permissions p JOIN mobile_sessions s
            ON p.agent_id = s.agent_id AND p.session_id = s.session_id WHERE p.grant_id = ?""", (grant_id,))
        current = sum(self._policy_revision(row, subject, MobileConversationOperation(row[7])) == row[8]
                      for row in rows)
        return len(rows), current

    async def record_approved_grant(self, grant: MobileGrantAuthority) -> None:
        """Persist exact consent only when every approved session is still eligible.

        The future browser authorization/credential layer must attest the
        approval before calling this trusted interface. No bearer is accepted.
        """
        async with self._transaction():
            await self._record_approved_grant(grant)

    async def _record_approved_grant(self, grant: MobileGrantAuthority) -> None:
        if (not grant.grant_id or type(grant.generation) is not int or grant.generation != 1
                or grant.revoked is not False or not grant.permissions or type(grant.expires_at) is not int
                or not self._local_subject(grant.subject)):
            raise ValueError("A new host-approved mobile grant is required")
        if grant.expires_at <= self._clock():
            raise MobileSessionUnavailable("Mobile session unavailable")
        targets = []
        for permission in grant.permissions:
            target = self._target(permission.agent_id, permission.session_id)
            revision = self._policy_revision(await self._session(target), grant.subject, permission.operation)
            if revision is None:
                raise MobileSessionUnavailable("Mobile session unavailable")
            targets.append((*target, permission.operation.value, revision))
        inserted = await self._db.fetch_one("""INSERT INTO mobile_grants
            (grant_id, issuer, subject, generation, expires_at) VALUES (?, ?, ?, 1, ?)
            ON CONFLICT (grant_id) DO NOTHING RETURNING generation""",
            (grant.grant_id, grant.subject.issuer, grant.subject.subject, grant.expires_at))
        if inserted is None:
            raise MobileSessionUnavailable("Mobile session unavailable")
        for target in targets:
            await self._db.execute("INSERT INTO mobile_grant_permissions VALUES (?, ?, ?, ?, ?)",
                                   (grant.grant_id, *target))

    async def revoke(self, grant_id: str) -> None:
        """Withdraw from the original durable authority, idempotently."""
        async with self._transaction():
            await self._revoke(grant_id)

    async def _revoke(self, grant_id: str) -> None:
        changed = await self._db.fetch_one("""UPDATE mobile_grants SET generation = generation + 1, revoked = TRUE
            WHERE grant_id = ? AND NOT revoked RETURNING grant_id""", (grant_id,))
        if changed is not None and self._on_revoked is not None:
            # Cancel promptly only if withdrawal actually commits. This is
            # common to explicit sign-out, rotation replay and host revocation.
            self._db.call_after_commit(lambda: self._on_revoked(grant_id))

    async def _check(self, grant_id: str, grant_generation: int, subject: MobileSubject,
                     permission: MobileConversationPermission,
                     expected: MobileContinuationScope | None = None, *,
                     credential_expires_at: int | None = None,
                     account_generation: int | None = None) -> MobileContinuationScope:
        """Read current authority for this exact target, under _transaction."""
        target = self._target(permission.agent_id, permission.session_id)
        if not self._local_subject(subject) or type(permission.operation) is not MobileConversationOperation:
            raise MobileSessionUnavailable("Mobile session unavailable")
        session = await self._session(target)
        grant = await self._db.fetch_one("""SELECT g.issuer, g.subject, g.generation, g.expires_at, g.revoked,
            p.policy_revision
            FROM mobile_grants g JOIN mobile_grant_permissions p ON p.grant_id = g.grant_id
            WHERE g.grant_id = ? AND p.agent_id = ? AND p.session_id = ? AND p.operation = ?""",
            (grant_id, *target, permission.operation.value))
        if grant is None or session is None:
            raise MobileSessionUnavailable("Mobile session unavailable")
        approved = frozenset({permission})
        grant_owner = MobileSubject(self._installation[0], grant[0], grant[1])
        access_owner = MobileSubject(self._installation[0], session[0], session[1])
        current = MobileContinuationScope(grant_id, grant_generation, session[2], subject, permission,
                                          credential_expires_at, account_generation)
        candidate = current if expected is None else expected
        revision = self._policy_revision(session, subject, permission.operation)
        if not permits_mobile_conversation(candidate, enabled=True,
                grant=MobileGrantAuthority(grant_id, grant[2], grant_owner, approved, grant[3], bool(grant[4])),
                access=MobileSessionAuthority(session[2], access_owner, permission.agent_id, permission.session_id),
                current_permissions=approved if revision == grant[5] else frozenset(),
                now=self._clock()):
            raise MobileSessionUnavailable("Mobile session unavailable")
        return current

    async def admit(self, grant_id: str, grant_generation: int, subject: MobileSubject,
                    permission: MobileConversationPermission) -> MobileContinuationScope:
        """Resolve current generations for an already authenticated mobile principal."""
        async with self._transaction():
            return await self._check(grant_id, grant_generation, subject, permission)

    def _aad(self, scope: MobileContinuationScope, sequence: int, role: str) -> bytes:
        return json.dumps(["kestrel-mobile-transcript-v1", *self._installation,
            scope.subject.issuer, scope.subject.subject, scope.permission.agent_id,
            str(scope.permission.session_id), sequence, role], separators=(",", ":")).encode()

    async def read(self, scope: MobileContinuationScope, *, max_messages: int) -> tuple[MobileSessionMessage, ...]:
        """Return a bounded tail, filtered before ordering and decryption."""
        if type(max_messages) is not int or not 0 < max_messages <= 1000:
            raise ValueError("A bounded history window is required")
        async with self._transaction():
            p = scope.permission
            if p.operation is not MobileConversationOperation.READ:
                raise MobileSessionUnavailable("Mobile session unavailable")
            await self._check(scope.grant_id, scope.grant_generation, scope.subject, p, scope)
            return await self._read_partition(scope, max_messages=max_messages)

    async def _read_partition(self, scope: MobileContinuationScope, *,
                              max_messages: int) -> tuple[MobileSessionMessage, ...]:
        """The enclosing transport must establish current scope under this transaction."""
        p = scope.permission
        rows = await self._db.fetch_all("""SELECT sequence, role, ciphertext FROM mobile_transcript
            WHERE agent_id = ? AND session_id = ? ORDER BY sequence DESC LIMIT ?""",
            (*self._target(p.agent_id, p.session_id), max_messages))
        return tuple(MobileSessionMessage(seq, role, self._cipher.decrypt(ciphertext,
            aad=self._aad(scope, seq, role)).decode()) for seq, role, ciphertext in reversed(rows))

    async def append(self, scope: MobileContinuationScope, role: MobileMessageRole, text: str) -> int:
        """Commit one protected transcript row; stale authority never writes."""
        if role not in ("user", "assistant") or not isinstance(text, str) or not text:
            raise ValueError("A typed mobile transcript message is required")
        async with self._transaction():
            p = scope.permission
            if p.operation is not MobileConversationOperation.CONTINUE:
                raise MobileSessionUnavailable("Mobile session unavailable")
            await self._check(scope.grant_id, scope.grant_generation, scope.subject, p, scope)
            target = self._target(p.agent_id, p.session_id)
            previous = await self._db.fetch_one("""SELECT MAX(sequence) FROM mobile_transcript
                WHERE agent_id = ? AND session_id = ?""", target)
            sequence = (previous[0] or 0) + 1
            ciphertext = self._cipher.encrypt(text, aad=self._aad(scope, sequence, role)).decode("ascii")
            await self._db.execute("INSERT INTO mobile_transcript VALUES (?, ?, ?, ?, ?)",
                                   (*target, sequence, role, ciphertext))
            return sequence
