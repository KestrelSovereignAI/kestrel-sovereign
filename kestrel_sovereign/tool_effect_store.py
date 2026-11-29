"""Content-free, durable admission records for governed tool effects.

This is an internal store. The host selects the identity and caller namespace;
neither an operation key nor a stored claim grants permission to execute.

Every operation key is single use (``admit``). The one exception is
``readmit_claim_free`` (#4091): a durable A2A cognition delivery that the host
itself re-claimed after its earlier attempt was fenced may hand an OPEN,
claim-free key to a new attempt. See that method for the exact conditions.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hashlib
import hmac
import logging
import math
import os
from typing import Literal, NoReturn
from uuid import uuid4

from kestrel_sdk._validation import stable_token
from kestrel_sdk.resources import ResourceConflict, ResourceError
from kestrel_sdk.security.encryption import get_fernet
from kestrel_sovereign.a2a.scope import NativeRecipientScope
from kestrel_sovereign.a2a.media import encode_inline_json
from kestrel_sovereign.a2a.stores.unified.base import NativeStoreConflict, UnifiedStoreBase
from kestrel_sovereign.security.envelope_keys import resolve_envelope_key
from kestrel_sovereign.storage.async_database import AsyncDatabase
from kestrel_sovereign.storage.initialization_errors import repository_initialization_errors


logger = logging.getLogger(__name__)


class ToolEffectIntegrityError(ResourceError):
    """The original journal cannot be opened; replacement would permit replay."""


class ToolEffectOperationConflict(NativeStoreConflict):
    """An operation key was reused with different input."""


class ToolEffectAttemptSuperseded(NativeStoreConflict):
    """This execution attempt no longer owns admission."""


class ToolEffectAttemptClosed(NativeStoreConflict):
    """The original attempt still exists but no longer admits this work."""


class ToolEffectClaimConflict(NativeStoreConflict):
    """A settlement does not match an original unsettled claim."""


class ToolEffectReconciliationRequired(NativeStoreConflict):
    """An existing operation cannot authorize another execution of its input."""

    def __init__(self, counts: dict[str, int]):
        super().__init__("tool effect operation requires reconciliation")
        self.counts = counts


class ToolEffectReadmissionRefused(ToolEffectReconciliationRequired):
    """A claim-free readmission was refused, so the key keeps today's refusal.

    ``reason`` names the failed condition. Every refusal is still a
    reconciliation requirement: the operation is never re-run.
    """

    def __init__(self, counts: dict[str, int], reason: str):
        super().__init__(counts)
        self.reason = reason


_READMISSION_SEAL = object()


def readmittable_cognition_consumers() -> frozenset[str]:
    """The only durable consumers whose fenced deliveries may be re-admitted.

    These are Core's three native A2A cognition consumers, read from their
    canonical inventory. No other consumer, tool or caller key qualifies.
    """
    from kestrel_sovereign.signals.sources import a2a_cognition_consumers

    return frozenset(consumer for consumer, _source in a2a_cognition_consumers())


class ClaimFreeReadmission:
    """Host authority to re-admit one re-claimed A2A cognition delivery's key.

    Only ``claim_free_readmission`` mints one, from the durable delivery the
    dispatcher has just claimed again. A re-claim alone does not prove that the
    fenced attempt's route has settled: an expired lease can be recovered from
    an owner whose route is still running. So the dispatcher mints none while
    any other route of its own for that delivery or key is unfinished, and the
    store supersedes only an attempt admitted in this same process, never one
    another process's route may still hold. It names one operation key and one
    live lease, and its first use spends it. It is never a tool argument or a
    request-supplied value, and the store re-checks its lease against the
    durable delivery ledger.
    """

    __slots__ = ('agent_id', 'consumer_id', 'delivery_id', 'delivery_attempt',
                 'client_key', '_lease_owner', '_lease_token', '_spent')

    def __init__(self, seal: object, *, agent_id: str, consumer_id: str, delivery_id: str,
                 delivery_attempt: int, client_key: str, lease_owner: str, lease_token: str):
        if seal is not _READMISSION_SEAL:
            raise TypeError('A claim-free readmission is minted only by claim_free_readmission')
        self.agent_id = agent_id
        self.consumer_id = consumer_id
        self.delivery_id = delivery_id
        self.delivery_attempt = delivery_attempt
        self.client_key = client_key
        self._lease_owner = lease_owner
        self._lease_token = lease_token
        self._spent = False

    def __repr__(self) -> str:
        return (f'ClaimFreeReadmission(consumer_id={self.consumer_id!r}, '
                f'delivery_id={self.delivery_id!r}, delivery_attempt={self.delivery_attempt})')

    def spend(self) -> bool:
        """Spend this authority; return whether an earlier use already had."""
        spent, self._spent = self._spent, True
        return spent


def claim_free_readmission(delivery: object, *, client_key: str) -> ClaimFreeReadmission | None:
    """Mint readmission authority for one re-claimed durable cognition delivery.

    ``delivery`` is the lease the dispatcher's durable cognition route holds.
    Return ``None`` unless it is one of the three A2A cognition consumers'
    rows, currently leased, and claimed at least once before: only then can an
    earlier attempt of the same input have been fenced. ``client_key`` is the
    journal key the route's turn will admit; the authority is bound to it.
    The caller must not mint while another of its routes for this delivery or
    key is unfinished; that route may still hold the attempt.
    """
    from kestrel_sovereign.signals.durable import LEASED, DurableDelivery

    if type(delivery) is not DurableDelivery:
        raise TypeError('Claim-free readmission requires the claimed durable delivery')
    stable_token(client_key, 'operation_id')
    if (delivery.consumer_id not in readmittable_cognition_consumers()
            or delivery.status != LEASED or not delivery.lease_owner or not delivery.lease_token
            or type(delivery.attempts) is not int or delivery.attempts < 2):
        return None
    return ClaimFreeReadmission(_READMISSION_SEAL, agent_id=delivery.agent_id,
        consumer_id=delivery.consumer_id, delivery_id=delivery.delivery_id,
        delivery_attempt=delivery.attempts, client_key=client_key,
        lease_owner=delivery.lease_owner, lease_token=delivery.lease_token)


@dataclass(frozen=True)
class ToolEffectAttempt:
    scope_digest: str
    operation_digest: str
    attempt_id: str
    _terminal: object = field(repr=False, compare=False)


@dataclass(frozen=True)
class ToolEffectClaim:
    attempt: ToolEffectAttempt
    claim_id: str


TOOL_EFFECT_OPERATIONS_SQL = "CREATE TABLE tool_effect_operations (scope_digest TEXT NOT NULL, operation_digest TEXT NOT NULL, request_digest TEXT NOT NULL, attempt_id TEXT NOT NULL, revision BIGINT NOT NULL, state TEXT NOT NULL CHECK(state IN ('OPEN', 'CLOSED')), latched BIGINT NOT NULL CHECK(latched IN (0, 1)), PRIMARY KEY(scope_digest, operation_digest))"

TOOL_EFFECT_OPERATIONS_COLUMNS = {
    'scope_digest': 'TEXT', 'operation_digest': 'TEXT', 'request_digest': 'TEXT',
    'attempt_id': 'TEXT', 'revision': 'BIGINT', 'state': 'TEXT', 'latched': 'BIGINT',
}

TOOL_EFFECT_CLAIMS_SQL = "CREATE TABLE tool_effect_claims (scope_digest TEXT NOT NULL, operation_digest TEXT NOT NULL, claim_id TEXT NOT NULL, attempt_id TEXT NOT NULL, parent_claim_id TEXT, registration_digest TEXT NOT NULL, args_digest TEXT NOT NULL, state TEXT NOT NULL CHECK(state IN ('STARTED', 'RETURNED_OK', 'RETURNED_ERROR', 'UNCONFIRMED', 'NOT_EXECUTED')), PRIMARY KEY(scope_digest, operation_digest, claim_id), FOREIGN KEY(scope_digest, operation_digest) REFERENCES tool_effect_operations(scope_digest, operation_digest))"

TOOL_EFFECT_CLAIMS_COLUMNS = dict.fromkeys((
    'scope_digest', 'operation_digest', 'claim_id', 'attempt_id', 'parent_claim_id',
    'registration_digest', 'args_digest', 'state',
), 'TEXT')


TOOL_EFFECT_SCHEMA_REVISION = 2

ClaimTerminal = Literal["RETURNED_OK", "RETURNED_ERROR", "UNCONFIRMED", "NOT_EXECUTED"]


class ToolEffectStore(UnifiedStoreBase):
    """Borrow the primary database and fence replays with acknowledged claims.

    Operation keys are single use; ``readmit_claim_free`` is the only path
    that hands an existing key to a new attempt.
    """

    def __init__(self, database: AsyncDatabase, *, scope: NativeRecipientScope,
                 terminal_timeout_seconds: float | None = None,
                 max_claim_free_readmissions: int | None = None):
        super().__init__(database.backend, owns_backend=False)
        timeout = (float(os.environ.get('KESTREL_TOOL_EFFECT_TERMINAL_TIMEOUT_S', '5'))
            if terminal_timeout_seconds is None else terminal_timeout_seconds)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('Tool effect terminal timeout must be finite and positive')
        self.terminal_timeout_seconds = float(timeout)
        readmissions = (int(os.environ.get('KESTREL_TOOL_EFFECT_MAX_CLAIM_FREE_READMISSIONS', '5'))
            if max_claim_free_readmissions is None else max_claim_free_readmissions)
        if type(readmissions) is not int or readmissions < 0:
            raise ValueError('Tool effect claim-free readmission cap must be a non-negative integer')
        # A delivery fenced on every attempt would otherwise be re-admitted
        # forever: A2A consumers retry without an attempt budget.
        self.max_claim_free_readmissions = readmissions
        # The current attempt of every operation this instance admitted that
        # has not closed. Only these can be superseded: a route of another
        # process may still hold any other attempt, and it is not visible here.
        self._admitted_here: dict[str, str] = {}
        self.recipient_id = scope.recipient_id
        self.database = database
        self.scope_digest = hashlib.sha256(encode_inline_json([
            "kestrel-tool-effect-scope-v2", scope.recipient_id, scope.tenant,
        ], sort_keys=True)).hexdigest()
        self._root: bytes | None = None
        self._initialization_lock = asyncio.Lock()

    @property
    def initialized(self) -> bool:
        """Whether the original envelope has been durably acknowledged."""
        return self._root is not None

    async def close(self) -> None:
        """Retire the borrowed handle without closing the primary database."""
        await super().close()
        self._root = None

    def _require_outermost(self) -> None:
        if self.database.owns_open_transaction is not False:
            raise ResourceConflict("tool effect journal requires its own durable transaction")

    async def initialize(self) -> None:
        if self._root is not None:
            return
        async with self._initialization_lock:
            if self._root is not None:
                return
            self._require_outermost()
            if not (self.is_sqlite or self.is_postgres):
                raise ValueError("tool effect journal requires SQLite or PostgreSQL")
            cipher = get_fernet()
            if cipher is None:
                raise ToolEffectIntegrityError("tool effect journal requires encryption")
            with repository_initialization_errors(
                integrity_error=ToolEffectIntegrityError,
                unknown_message="tool effect initialization requires reconciliation",
            ):
                async with self.database.migration_lock("kestrel-tool-effect-schema-v1"):
                    await self.database.execute(
                        "CREATE TABLE IF NOT EXISTS tool_effect_schema (singleton BIGINT PRIMARY KEY, revision BIGINT NOT NULL)"
                    )
                    revision = await self.database.fetchone("SELECT revision FROM tool_effect_schema WHERE singleton = 1")
                    if revision is not None and revision[0] != TOOL_EFFECT_SCHEMA_REVISION:
                        raise ToolEffectIntegrityError("unsupported tool effect schema revision")
                    if revision is None:
                        binary = "BYTEA" if self.is_postgres else "BLOB"
                        for sql in (
                            f"CREATE TABLE tool_effect_keys (key_id TEXT PRIMARY KEY, scope_digest TEXT NOT NULL UNIQUE, wrapped_key {binary} NOT NULL)",
                            TOOL_EFFECT_OPERATIONS_SQL,
                            TOOL_EFFECT_CLAIMS_SQL,
                        ):
                            await self.database.execute(sql)
                        await self.database.execute(
                            "INSERT INTO tool_effect_schema(singleton, revision) VALUES (1, ?)",
                            (TOOL_EFFECT_SCHEMA_REVISION,),
                        )
                    # A completed revision never silently recreates lost tables.
                    await self.database.fetchone("SELECT request_digest, attempt_id, revision, state, latched FROM tool_effect_operations WHERE 1 = 0")
                    await self.database.fetchone("SELECT claim_id, attempt_id, parent_claim_id, registration_digest, args_digest, state FROM tool_effect_claims WHERE 1 = 0")
                    row = await self.database.fetchone("SELECT wrapped_key FROM tool_effect_keys WHERE scope_digest = ?", (self.scope_digest,))
                    has_dependents = False
                    if row is None:
                        for table in ("tool_effect_operations", "tool_effect_claims"):
                            if await self.database.fetchone(f"SELECT 1 FROM {table} WHERE scope_digest = ? LIMIT 1", (self.scope_digest,)):
                                has_dependents = True
                    root, new_envelope = resolve_envelope_key(
                        cipher, bytes(row[0]) if row is not None else None,
                        has_dependents=has_dependents, integrity_error=ToolEffectIntegrityError,
                        missing_message="original tool effect envelope key is missing",
                        unavailable_message="tool effect envelope cannot be opened; restore its original KESTREL_DATA_KEY or complete offline key rotation",
                        invalid_message="invalid tool effect envelope key",
                    )
                    if new_envelope is not None:
                        await self.database.execute(
                            "INSERT INTO tool_effect_keys(key_id, scope_digest, wrapped_key) VALUES (?, ?, ?)",
                            (self.scope_digest + ":v1", self.scope_digest, new_envelope),
                        )
            self._root = root

    def _digest(self, domain: str, value: object) -> str:
        if self._root is None:
            raise RuntimeError("tool effect journal must be initialized")
        return hmac.new(self._root, encode_inline_json([domain, value], sort_keys=True), hashlib.sha256).hexdigest()

    def _require_scope(self, attempt: ToolEffectAttempt) -> None:
        if attempt.scope_digest != self.scope_digest:
            raise ResourceConflict("tool effect attempt belongs to another scope")
        if self._root is None:
            raise RuntimeError("tool effect journal must be initialized")
        self._require_outermost()
        from kestrel_sovereign.storage.original_tool_effect_finish import _OriginalToolEffectFinish

        if type(attempt._terminal) is not _OriginalToolEffectFinish:
            raise ResourceConflict('tool effect attempt lacks its original native backing')
        attempt._terminal.require_attempt(self, attempt)

    async def _counts(self, operation: str) -> dict[str, int]:
        counts = dict(returned_ok=0, returned_error=0, unconfirmed=0, unsettled=0, not_executed=0)
        for state, count in await self.database.fetchall(
            "SELECT state, COUNT(*) FROM tool_effect_claims WHERE scope_digest = ? AND operation_digest = ? GROUP BY state",
            (self.scope_digest, operation),
        ):
            counts["unsettled" if state == "STARTED" else state.lower()] = count
        return counts

    async def _refuse_inactive_attempt(self, attempt: ToolEffectAttempt) -> NoReturn:
        row = await self.database.fetchone(
            "SELECT attempt_id FROM tool_effect_operations WHERE scope_digest = ? AND operation_digest = ?",
            (self.scope_digest, attempt.operation_digest),
        )
        if row is not None and row[0] == attempt.attempt_id:
            raise ToolEffectAttemptClosed("tool effect attempt is closed or stopped")
        raise ToolEffectAttemptSuperseded("tool effect attempt was superseded or is absent")

    async def admit(self, *, namespace: object, client_key: str, request: object) -> ToolEffectAttempt:
        self._require_outermost()
        stable_token(client_key, "operation_id")
        operation = self._digest("op-v2", [namespace, client_key])
        request_digest = self._digest("request-v2", request)
        from kestrel_sovereign.storage.original_tool_effect_finish import _OriginalToolEffectFinish

        attempt_id = str(uuid4())
        terminal = await _OriginalToolEffectFinish.prepare(self,
            (self.scope_digest, operation, attempt_id))
        attempt = ToolEffectAttempt(self.scope_digest, operation, attempt_id, terminal)
        async with self.write_transaction():
            created = await self.database.execute(
                "INSERT INTO tool_effect_operations(scope_digest, operation_digest, request_digest, attempt_id, revision, state, latched) VALUES (?, ?, ?, ?, 0, 'OPEN', 0) ON CONFLICT(scope_digest, operation_digest) DO NOTHING",
                (self.scope_digest, operation, request_digest, attempt.attempt_id),
            )
            # The same row lock serializes supersession and effect admission.
            await self.database.execute(
                "UPDATE tool_effect_operations SET revision = revision + 1 WHERE scope_digest = ? AND operation_digest = ?",
                (self.scope_digest, operation),
            )
            row = await self.database.fetchone("SELECT request_digest FROM tool_effect_operations WHERE scope_digest = ? AND operation_digest = ?", (self.scope_digest, operation))
            if row[0] != request_digest:
                raise ToolEffectOperationConflict("tool effect operation key has different input")
            # CLOSED records a physical transition, not proof that its COMMIT
            # acknowledgment reached the original caller. Every operation key
            # is single use here, including claim-free and NOT_EXECUTED
            # closures. A new explicit intention requires a fresh key; no later
            # writer or process restart may turn uncertain closure into
            # readmission. The one exception is readmit_claim_free: an OPEN,
            # claim-free key of a re-claimed A2A cognition delivery, decided
            # from durable counts under this same row lock, never from a
            # caller's acknowledgement.
            if created != 1:
                raise ToolEffectReconciliationRequired(await self._counts(operation))
            await self.database.execute(
                "UPDATE tool_effect_operations SET attempt_id = ?, state = 'OPEN', latched = 0 WHERE scope_digest = ? AND operation_digest = ?",
                (attempt.attempt_id, self.scope_digest, operation),
            )
        terminal.admitted(attempt)
        self._admitted_here[operation] = attempt.attempt_id
        return attempt

    async def readmit_claim_free(self, *, namespace: object, client_key: str, request: object,
                                 authority: ClaimFreeReadmission) -> ToolEffectAttempt:
        """Hand an interrupted, claim-free key to a new attempt (#4091).

        This is the single exception to ``admit``'s single use. It applies
        only with ``authority`` from ``claim_free_readmission`` and only when,
        read under the operation row lock in one write transaction:

        - the request digest is the original one (else the key conflicts);
        - the operation is still OPEN: its attempt never closed. A CLOSED row,
          claim-free or not, may have been acknowledged and keeps its refusal;
        - it is not latched, and every claim it has is NOT_EXECUTED, so no
          effect started. STARTED, RETURNED_OK, RETURNED_ERROR and UNCONFIRMED
          all keep the reconcile-first refusal;
        - the current attempt was admitted by this instance, so every route
          that could hold it runs in this process, where the dispatcher mints
          no authority until that route has finished. A route of another
          process (an owner whose lease was recovered while its host slept)
          may still hold any other attempt;
        - the authority's lease is durably the one an A2A cognition consumer
          holds now for that delivery attempt;
        - the delivery's earlier attempts (each one a possible re-admission,
          counted by the ledger's attempt number) number at most
          ``max_claim_free_readmissions``.

        It then supersedes the old attempt with a new ``attempt_id``. The old
        attempt's ``claim``, ``settle`` and ``finish`` compare ``attempt_id``
        under the same row lock, so they fail as superseded; a claim or a
        CLOSED write that won the lock first makes this readmission refuse.
        """
        self._require_outermost()
        stable_token(client_key, "operation_id")
        if type(authority) is not ClaimFreeReadmission:
            raise TypeError('Claim-free readmission requires host-minted authority')
        # Spend before the first await, so concurrent use cannot share one.
        previously_spent = authority.spend()
        operation = self._digest("op-v2", [namespace, client_key])
        request_digest = self._digest("request-v2", request)
        from kestrel_sovereign.storage.original_tool_effect_finish import _OriginalToolEffectFinish

        attempt_id = str(uuid4())
        terminal = await _OriginalToolEffectFinish.prepare(self,
            (self.scope_digest, operation, attempt_id))
        attempt = ToolEffectAttempt(self.scope_digest, operation, attempt_id, terminal)
        readmission = authority.delivery_attempt - 1
        async with self.write_transaction():
            locked = await self.database.execute(
                "UPDATE tool_effect_operations SET revision = revision + 1 WHERE scope_digest = ? AND operation_digest = ?",
                (self.scope_digest, operation),
            )
            if locked != 1:
                raise ToolEffectReadmissionRefused(await self._counts(operation), 'absent')
            request_row, state, latched, current_attempt = await self.database.fetchone(
                "SELECT request_digest, state, latched, attempt_id FROM tool_effect_operations WHERE scope_digest = ? AND operation_digest = ?",
                (self.scope_digest, operation),
            )
            if request_row != request_digest:
                raise ToolEffectOperationConflict("tool effect operation key has different input")
            counts = await self._counts(operation)
            reason = None
            if previously_spent:
                reason = 'spent'
            elif (authority.client_key != client_key or authority.agent_id != self.recipient_id
                    or authority.consumer_id not in readmittable_cognition_consumers()):
                reason = 'foreign'
            elif state != 'OPEN':
                reason = 'closed'
            elif latched:
                reason = 'latched'
            elif any(count for name, count in counts.items() if name != 'not_executed'):
                reason = 'effects'
            elif self._admitted_here.get(operation) != current_attempt:
                reason = 'other_process'
            elif not await self._holds_readmission_lease(authority):
                reason = 'lease'
            elif readmission > self.max_claim_free_readmissions:
                reason = 'cap'
                logger.warning(
                    "Tool-effect re-admission cap reached for durable A2A cognition delivery %s "
                    "(consumer %s, attempt %d): at most %d re-admissions; the delivery now "
                    "requires reconciliation",
                    authority.delivery_id, authority.consumer_id, authority.delivery_attempt,
                    self.max_claim_free_readmissions,
                )
            if reason is not None:
                raise ToolEffectReadmissionRefused(counts, reason)
            await self.database.execute(
                "UPDATE tool_effect_operations SET attempt_id = ?, state = 'OPEN', latched = 0 WHERE scope_digest = ? AND operation_digest = ?",
                (attempt.attempt_id, self.scope_digest, operation),
            )
        terminal.admitted(attempt)
        self._admitted_here[operation] = attempt.attempt_id
        logger.warning(
            "Re-admitted claim-free tool-effect operation for durable A2A cognition delivery %s "
            "(consumer %s, attempt %d, re-admission %d of at most %d, %d not-executed claims)",
            authority.delivery_id, authority.consumer_id, authority.delivery_attempt,
            readmission, self.max_claim_free_readmissions, counts['not_executed'],
        )
        return attempt

    async def _holds_readmission_lease(self, authority: ClaimFreeReadmission) -> bool:
        """Whether the authority's lease is durably live for its delivery attempt."""
        from kestrel_sovereign.signals.durable import DurableSignalStore

        return await DurableSignalStore.holds_lease_at_attempt(self.database,
            agent_id=authority.agent_id, consumer_id=authority.consumer_id,
            delivery_id=authority.delivery_id, lease_owner=authority._lease_owner,
            lease_token=authority._lease_token, attempts=authority.delivery_attempt)

    async def claim(self, attempt: ToolEffectAttempt, *, registration: object,
                    arguments: object, parent: ToolEffectClaim | None = None) -> ToolEffectClaim:
        self._require_scope(attempt)
        if parent is not None and parent.attempt != attempt:
            raise ToolEffectAttemptSuperseded("parent claim belongs to another attempt")
        registration_digest = self._digest("registration-v2", registration)
        args_digest = self._digest("args-v2", arguments)
        claim = ToolEffectClaim(attempt, str(uuid4()))
        async with self.write_transaction():
            changed = await self.database.execute(
                "UPDATE tool_effect_operations SET revision = revision + 1 WHERE scope_digest = ? AND operation_digest = ? AND attempt_id = ? AND state = 'OPEN' AND latched = 0",
                (self.scope_digest, attempt.operation_digest, attempt.attempt_id),
            )
            if changed != 1:
                await self._refuse_inactive_attempt(attempt)
            await self.database.execute(
                "INSERT INTO tool_effect_claims(scope_digest, operation_digest, claim_id, attempt_id, parent_claim_id, registration_digest, args_digest, state) VALUES (?, ?, ?, ?, ?, ?, ?, 'STARTED')",
                (self.scope_digest, attempt.operation_digest, claim.claim_id, attempt.attempt_id,
                 parent.claim_id if parent is not None else None, registration_digest, args_digest),
            )
        return claim

    async def settle(self, claim: ToolEffectClaim, *, state: ClaimTerminal) -> None:
        self._require_scope(claim.attempt)
        if state not in {"RETURNED_OK", "RETURNED_ERROR", "UNCONFIRMED", "NOT_EXECUTED"}:
            raise ValueError("invalid tool effect claim terminal state")
        attempt = claim.attempt
        async with self.write_transaction():
            # Only a live attempt can attest that it never dispatched. A closed
            # attempt may still settle a real outcome while its owners drain.
            changed = await self.database.execute(
                "UPDATE tool_effect_operations SET revision = revision + 1 WHERE scope_digest = ? AND operation_digest = ? AND attempt_id = ? AND (? <> 'NOT_EXECUTED' OR state = 'OPEN')",
                (self.scope_digest, attempt.operation_digest, attempt.attempt_id, state),
            )
            if changed != 1:
                await self._refuse_inactive_attempt(attempt)
            changed = await self.database.execute(
                "UPDATE tool_effect_claims SET state = ? WHERE scope_digest = ? AND operation_digest = ? AND claim_id = ? AND attempt_id = ? AND state = 'STARTED'",
                (state, self.scope_digest, attempt.operation_digest, claim.claim_id, attempt.attempt_id),
            )
            if changed != 1:
                raise ToolEffectClaimConflict("tool effect claim is already terminal or absent")
            if state == "UNCONFIRMED":
                await self.database.execute(
                    "UPDATE tool_effect_operations SET latched = 1 WHERE scope_digest = ? AND operation_digest = ?",
                    (self.scope_digest, attempt.operation_digest),
                )

    async def finish(self, attempt: ToolEffectAttempt, *, unconfirmed: bool = False) -> None:
        self._require_scope(attempt)
        await attempt._terminal.finish(unconfirmed=unconfirmed)
        # CLOSED is never re-admitted; an attempt that failed to close stays.
        if self._admitted_here.get(attempt.operation_digest) == attempt.attempt_id:
            del self._admitted_here[attempt.operation_digest]
