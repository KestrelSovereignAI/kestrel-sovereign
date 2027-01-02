"""Encrypted, account-scoped admissions and one-shot effects for sponsored direct channels."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from datetime import timedelta
from uuid import UUID

import anyio
import asyncpg
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from kestrel_sdk.channels.webhook import (
    IncomingSelection,
    IncomingText,
    PrivateReply,
    ReplyButton,
    UnsupportedMedia,
)
from kestrel_sdk.isolated_feature.protocol import ProtocolError, validate_host_ingress_payload
from kestrel_sdk.spending import CostCeiling, Expense, SpendingWindow
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from ..async_ownership import acquire_lock_keeping_cancellation
from ..execution_custody import execution_observation_error
from ..signals.sources.channels import build_channel_message_registration
from .sponsor_budget import SponsorBudget
from .sponsor_dispatch import DispatchAuthority, SponsorPolicy, sponsored_dispatch


class PrivateRoute(BaseModel):
    """A new generation, owner or peer must never inherit an old conversation."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
    session: UUID = Field(repr=False)
    conversation_id: UUID = Field(repr=False)
    owner: str = Field(min_length=1, repr=False)
    companion: str = Field(min_length=1, repr=False)
    did: str = Field(min_length=1, repr=False)
    generation: int = Field(ge=0)
    expires_at: AwareDatetime


class DeliveryNotice(BaseModel):
    """A host-owned response to an applied control. Contains no participant text."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
    kind: str = Field(min_length=1, max_length=64)
    expires_at: AwareDatetime


def _routing_only(event: IncomingText | UnsupportedMedia):
    if isinstance(event, IncomingText):
        return event.model_copy(update={"text": "[redacted]"})
    return event


class PrivateTurn(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
    route: PrivateRoute = Field(repr=False)
    event: IncomingText | UnsupportedMedia = Field(discriminator="kind", repr=False)
    reply: str | None = Field(default=None, min_length=1, repr=False)
    quote: CostCeiling
    delivery_rate_micros: int | None = Field(
        default=None, strict=True, ge=0, exclude_if=lambda rate: rate is None
    )
    notice: DeliveryNotice | None = Field(
        default=None, repr=False, exclude_if=lambda value: value is None
    )

    @property
    def requires_model(self) -> bool:
        return self.notice is None and isinstance(self.event, IncomingText)


class TurnRefused(RuntimeError):
    """A previously queued turn no longer has authority to proceed."""


Resolver = Callable[
    [asyncpg.Connection, IncomingText | IncomingSelection | UnsupportedMedia], Awaitable[PrivateRoute | None]
]
NoticeResolver = Callable[
    [asyncpg.Connection, IncomingText, str], Awaitable[tuple[PrivateRoute, str] | None]
]


class DeliveryEvidence:
    """Settle receipts with or without a running outbound worker."""

    def __init__(self, budget: SponsorBudget, account: str):
        self.budget, self.account = budget, account

    def receipt_scope(self, receipt: bytes) -> bytes:
        if not receipt:
            raise TurnRefused("Empty receipt")
        prefix = json.dumps([self.budget.campaign, self.account]).encode()
        return hashlib.sha256(prefix + receipt).digest()

    async def delivered(self, conn, receipt: bytes) -> bool:
        receipt = self.receipt_scope(receipt)
        # Serialize with acceptance even when Meta's status beats the HTTP response.
        await self.budget.lock(conn)
        if await conn.fetchval(
            "SELECT TRUE FROM kestrel_sponsor_expenses WHERE campaign=$1 AND receipt=$2 AND actual IS NOT NULL",
            self.budget.campaign,
            receipt,
        ):
            return False
        await conn.execute(
            "INSERT INTO kestrel_private_evidence(receipt) VALUES($1) ON CONFLICT DO NOTHING", receipt
        )
        return await self.match_receipt(conn, receipt)

    async def match_receipt(self, conn, receipt: bytes) -> bool:
        if not await conn.fetchval("SELECT TRUE FROM kestrel_private_evidence WHERE receipt=$1", receipt):
            return False
        confirmed = await self.budget.confirm_delivery(conn, receipt)
        if confirmed:
            await conn.execute(
                """
                UPDATE kestrel_private_inbox SET state='delivered',receipt=NULL WHERE receipt=$1 AND state='accepted' AND campaign=$2 AND account=$3
            """,
                receipt,
                self.budget.campaign,
                self.account,
            )
            await conn.execute("DELETE FROM kestrel_private_evidence WHERE receipt=$1", receipt)
        return confirmed


@asynccontextmanager
async def _poll_resources() -> AsyncIterator[AsyncExitStack]:
    # Keep checkout, selector and poll in their original task. Only shield
    # teardown, including the selector's own asynchronous exit and pool reset.
    with anyio.CancelScope() as scope:
        async with AsyncExitStack() as resources:
            try:
                yield resources
            finally:
                scope.shield = True
    await anyio.lowlevel.checkpoint_if_cancelled()


class PrivateInbox(DeliveryEvidence):
    """All admissions use the caller's transaction. The worker owns a pooled session lock.

    After a crash we resume queued work and saved replies. A committed effect claim
    without its result is ambiguous and must never be replayed.
    """

    def __init__(
        self,
        *,
        pool: asyncpg.Pool,
        account: str,
        key: bytes,
        budget: SponsorBudget,
        window: SpendingWindow,
        resolve: Resolver,
        quote: CostCeiling,
        sponsor_policy: SponsorPolicy | None = None,
        resolve_notice: NoticeResolver | None = None,
    ):
        if len(key) != 32 or not account or not quote.model or not quote.delivery:
            raise ValueError("Require an account, independent 256-bit key, and both costs")
        if budget.delivery_rate_micros is not None and budget.delivery_rate_micros > quote.delivery:
            raise ValueError("Reviewed delivery rate exceeds the reservation")
        super().__init__(budget, account)
        self.pool, self.cipher = pool, AESGCM(key)
        self.window, self.resolve = window, resolve
        self.evidence_retention = timedelta(days=build_channel_message_registration().retention_days)
        self.quote = quote
        self.sponsor_policy = sponsor_policy
        self.resolve_notice = resolve_notice

    @staticmethod
    async def install(conn: asyncpg.Connection) -> None:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS kestrel_private_inbox (
                sequence BIGSERIAL UNIQUE,
                operation BYTEA PRIMARY KEY, campaign TEXT NOT NULL, account TEXT NOT NULL,
                session UUID, sealed BYTEA, receipt BYTEA UNIQUE,
                state TEXT NOT NULL CHECK(state IN ('discarded','queued','generating','ready',
                       'sending','accepted','delivered','unknown')),
                CHECK ((session IS NULL) = (sealed IS NULL))
            );
            ALTER TABLE kestrel_private_inbox ADD COLUMN IF NOT EXISTS retry_at TIMESTAMPTZ;
            CREATE INDEX IF NOT EXISTS kestrel_private_session
                ON kestrel_private_inbox(campaign,account,session,sequence);
            CREATE INDEX IF NOT EXISTS kestrel_private_pending
                ON kestrel_private_inbox(campaign,account,session,sequence)
                WHERE state IN ('queued','generating','ready','sending');
            CREATE TABLE IF NOT EXISTS kestrel_private_choices (
                operation BYTEA PRIMARY KEY, campaign TEXT NOT NULL, account TEXT NOT NULL,
                session UUID NOT NULL, receipt BYTEA UNIQUE, permit BYTEA NOT NULL,
                deny BYTEA NOT NULL, approved BOOLEAN, created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
                expires_at TIMESTAMPTZ NOT NULL
            );
            ALTER TABLE kestrel_private_choices
                ALTER COLUMN receipt DROP NOT NULL,
                ADD COLUMN IF NOT EXISTS selected_receipt BYTEA;
            CREATE TABLE IF NOT EXISTS kestrel_private_evidence (
                receipt BYTEA PRIMARY KEY, observed_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
            );
            CREATE INDEX IF NOT EXISTS kestrel_private_evidence_age ON kestrel_private_evidence(observed_at);
        """)

    def _seal(self, operation: bytes, turn: PrivateTurn) -> bytes:
        nonce = os.urandom(12)
        return nonce + self.cipher.encrypt(nonce, turn.model_dump_json().encode(), operation)

    def _open(self, row) -> PrivateTurn:
        data = row["sealed"]
        turn = PrivateTurn.model_validate_json(self.cipher.decrypt(data[:12], data[12:], row["operation"]))
        if turn.route.session != row["session"]:
            raise TurnRefused("Invalid session")
        return turn

    async def observe(self, conn, operation: bytes) -> bool:
        """Insert a terminal tombstone even for an unbound or denied message."""
        if not conn.is_in_transaction() or len(operation) != 32:
            raise ValueError("Require a transaction and keyed event digest")
        return bool(
            await conn.fetchval(
                """
            INSERT INTO kestrel_private_inbox(operation,campaign,account,state)
            VALUES ($1,$2,$3,'discarded') ON CONFLICT DO NOTHING RETURNING TRUE
        """,
                operation,
                self.budget.campaign,
                self.account,
            )
        )

    async def _notice(self, conn, event, notice: DeliveryNotice):
        if self.resolve_notice is None or not isinstance(event, IncomingText):
            return None
        resolved = await self.resolve_notice(conn, event, notice.kind)
        if resolved is None:
            return None
        route, reply = resolved
        until = min(route.expires_at, notice.expires_at)
        if not reply.strip() or until <= await conn.fetchval("SELECT clock_timestamp()"):
            return None
        return route.model_copy(update={"expires_at": until}), reply

    async def enqueue(
        self,
        conn,
        operation: bytes,
        event: IncomingText | UnsupportedMedia,
        *,
        notice: DeliveryNotice | None = None,
    ) -> bool:
        reply = None
        if notice is not None:
            event = _routing_only(event)
            resolved = await self._notice(conn, event, notice)
            if resolved is None:
                return False
            route, reply = resolved
        else:
            route = await self.resolve(conn, event)
        if route is None:
            return False
        quote = self.quote
        if notice is not None or isinstance(event, UnsupportedMedia):
            quote = CostCeiling(0, quote.delivery, quote.overhead)
        if not await self.budget.reserve(conn, self.window, operation, route.session.bytes, quote):
            return False
        turn = PrivateTurn(
            route=route,
            event=event,
            quote=quote,
            delivery_rate_micros=self.budget.delivery_rate_micros,
            reply=reply,
            notice=notice,
        )
        if not await conn.fetchval(
            """
            UPDATE kestrel_private_inbox SET state='queued',session=$2,sealed=$3
            WHERE operation=$1 AND campaign=$4 AND account=$5 AND state='discarded' RETURNING TRUE
        """,
            operation,
            route.session,
            self._seal(operation, turn),
            self.budget.campaign,
            self.account,
        ):
            raise TurnRefused("Missing admission record")
        return True

    async def forget(self, conn, session: UUID) -> None:
        await self.budget.cancel_binding(conn, session.bytes)
        await conn.execute(
            "DELETE FROM kestrel_private_choices WHERE campaign=$1 AND account=$2 AND session=$3",
            self.budget.campaign,
            self.account,
            session,
        )
        await conn.execute(
            """
            UPDATE kestrel_private_inbox SET state='discarded',session=NULL,sealed=NULL,receipt=NULL
            WHERE campaign=$1 AND account=$2 AND session=$3
        """,
            self.budget.campaign,
            self.account,
            session,
        )

    async def _reap(self, conn):
        """Return unused reserves after an offline, cascading host deletion."""
        await conn.execute("DELETE FROM kestrel_private_choices WHERE expires_at<=clock_timestamp()")
        # Only transient receipt hashes expire. The sponsor ledger retains
        # every unresolved claim until separately verified settlement.
        await conn.execute(
            "DELETE FROM kestrel_private_evidence WHERE observed_at <= clock_timestamp() - $1::interval",
            self.evidence_retention,
        )
        rows = await conn.fetch(
            """
            SELECT DISTINCT i.operation FROM kestrel_private_inbox i
            JOIN kestrel_sponsor_expenses e USING(campaign,operation)
            WHERE i.campaign=$1 AND i.account=$2 AND i.state='discarded'
              AND e.claimed_at IS NULL AND e.actual IS NULL
        """,
            self.budget.campaign,
            self.account,
        )
        if rows:
            async with conn.transaction():
                for row in rows:
                    await self.budget.cancel_operation(conn, row["operation"])

    async def _session_heads(self, conn):
        """Bound each fetch without skipping a busy owner's first turn."""
        page_size = self.pool.get_max_size()
        after = 0
        while True:
            rows = await conn.fetch(
                """
                SELECT session,operation,sequence FROM (
                SELECT DISTINCT ON (session) session,operation,sequence,retry_at
                FROM kestrel_private_inbox WHERE campaign=$1 AND account=$2
                    AND state IN ('queued','generating','ready','sending')
                ORDER BY session,sequence) AS heads
                WHERE sequence>$3 AND (retry_at IS NULL OR retry_at<=clock_timestamp())
                ORDER BY sequence LIMIT $4
            """,
                self.budget.campaign,
                self.account,
                after,
                page_size,
            )
            for row in rows:
                yield row
            if len(rows) < page_size:
                return
            after = rows[-1]["sequence"]

    @asynccontextmanager
    async def next(
        self,
        *,
        select: Callable[[asyncpg.Connection], AbstractAsyncContextManager[PrivateInbox | None]]
        | None = None,
    ) -> AsyncIterator[ChannelWork | None]:
        """Poll on one pooled connection, holding one worker lock per conversation.

        A trusted host can supply a selector context to fence policy selection
        on this connection before any inbox access. It may yield None to skip
        the poll or an inbox with the same pool, account, campaign and spending
        window. Leave no transaction open at yield and let poll errors and
        cancellation propagate. The context stays entered through dispatch and
        cleanup; Core alone returns the connection.
        """
        async with _poll_resources() as resources:
            conn = await resources.enter_async_context(self.pool.acquire())
            inbox = self if select is None else await resources.enter_async_context(select(conn))
            if conn.is_in_transaction():
                raise RuntimeError("Private inbox selector left a transaction open")
            if inbox is None:
                yield None
                return
            if (
                not isinstance(inbox, PrivateInbox)
                or inbox.pool is not self.pool
                or inbox.account != self.account
                or inbox.budget.campaign != self.budget.campaign
                or inbox.window != self.window
            ):
                raise ValueError("Private inbox selector returned a different scope")
            await inbox._reap(conn)
            async for candidate in inbox._session_heads(conn):
                session = str(candidate["session"])
                if not await conn.fetchval("SELECT pg_try_advisory_lock(hashtextextended($1,0))", session):
                    continue
                try:
                    row = await conn.fetchrow(
                        """
                        SELECT * FROM kestrel_private_inbox WHERE operation=$1
                        AND state IN ('queued','generating','ready','sending') AND session=$2
                        AND (retry_at IS NULL OR retry_at<=clock_timestamp())
                    """,
                        candidate["operation"],
                        candidate["session"],
                    )
                    if row is not None:
                        work = ChannelWork(inbox, conn, row)
                        async with work._poll_dispatch():
                            yield work
                        return
                finally:
                    with anyio.CancelScope(shield=True):
                        await conn.execute("SELECT pg_advisory_unlock(hashtextextended($1,0))", session)
            yield None


class ChannelWork:
    def __init__(self, inbox: PrivateInbox, conn, row):
        self.inbox, self.conn, self.operation = inbox, conn, row["operation"]
        self.turn, self.state = inbox._open(row), row["state"]
        self._dispatch_lock = asyncio.Lock()
        self._dispatch_finished = False

    @asynccontextmanager
    async def _poll_dispatch(self):
        # Withdrawal during a turn and cancellation during its drain are
        # independent. Keep both originals instead of relying on __context__.
        withdrawal = None
        try:
            yield
        except asyncio.CancelledError as error:
            withdrawal = error
            raise
        finally:
            try:
                await self.finish_dispatch()
            except asyncio.CancelledError as error:
                if withdrawal is None:
                    raise
                raise execution_observation_error(withdrawal, error, prefer_cancellation=True)

    async def finish_dispatch(self):
        # Stop new borrowers before waiting for an in-flight transaction.
        self._dispatch_finished = True
        # Shield level-triggered withdrawal while a borrower owns the
        # connection. Retain direct task cancellations until it is safe
        # to unlock the conversation and return the connection.
        with anyio.CancelScope(shield=True):
            cancelled = await acquire_lock_keeping_cancellation(self._dispatch_lock)
            self._dispatch_lock.release()
        if cancelled is not None:
            raise cancelled

    @asynccontextmanager
    async def dispatch_connection(self):
        async with self._dispatch_lock:
            if self._dispatch_finished:
                raise TurnRefused("Dispatch finished")
            self.require_dispatch_boundary()
            yield self.conn

    @asynccontextmanager
    async def dispatch_transaction(self):
        async with self.dispatch_connection() as conn, conn.transaction():
            yield conn

    async def is_generating(self, conn) -> bool:
        # Host binding, campaign, inbox. Same order as withdrawal.
        box, turn = self.inbox, self.turn
        if not turn.requires_model or await box.resolve(conn, turn.event) != turn.route:
            return False
        await box.budget.lock(conn)
        return bool(await conn.fetchval(
            """SELECT TRUE FROM kestrel_private_inbox WHERE operation=$1
                 AND campaign=$2 AND account=$3 AND session=$4
                 AND state='generating' FOR SHARE""",
            self.operation, box.budget.campaign, box.account, turn.route.session,
        ))

    def require_dispatch_boundary(self):
        if self.conn.is_in_transaction():
            raise TurnRefused("A paid claim requires its own committed transaction")

    async def dispatch_scope(self):
        """Derive authority from this inbox's own accepted message and live binding."""
        from contextlib import nullcontext

        box, turn = self.inbox, self.turn
        if box.sponsor_policy is None:
            return nullcontext()

        grant = DispatchAuthority(
            box.pool, box.budget, box.window, self.operation, turn.route.session.bytes,
            min(box.window.ends_at, turn.route.expires_at), self.is_generating, self.dispatch_connection,
        )
        return sponsored_dispatch(grant, box.sponsor_policy)

    async def unsent(self):
        """Only a definitive pre-send failure can release a dispatched claim."""
        async with self.conn.transaction():
            await self.inbox.budget.reconcile(self.conn, self.operation, Expense.DELIVERY, 0)
            await self.conn.execute(
                """
                 UPDATE kestrel_private_inbox SET state='discarded',session=NULL,sealed=NULL
                  WHERE operation=$1 AND state='sending'
            """,
                self.operation,
            )
        self.state = "discarded"

    async def defer_preparation(self, delay: float) -> bool:
        """Back off only a saved reply with no delivery claim, never past its authority."""
        return bool(await self.conn.fetchval(
            """
            UPDATE kestrel_private_inbox SET retry_at=LEAST($2, clock_timestamp()+$3::interval)
            WHERE operation=$1 AND state='ready' AND clock_timestamp()<$2 RETURNING TRUE
            """,
            self.operation,
            min(self.turn.route.expires_at, self.inbox.window.ends_at),
            timedelta(seconds=delay),
        ))

    async def discard(self):
        await self.finish_dispatch()
        async with self.conn.transaction():
            await self.inbox.budget.cancel_operation(self.conn, self.operation)
            await self.conn.execute(
                """
                UPDATE kestrel_private_inbox SET session=NULL,sealed=NULL,
                state=CASE WHEN state IN ('sending','generating') THEN 'unknown' ELSE 'discarded' END
                WHERE operation=$1 AND state IN ('queued','ready','generating','sending')
            """,
                self.operation,
            )

    async def claim(self, item: Expense):
        """Commit before the external effect, after the host has prepared all other inputs."""
        self.require_dispatch_boundary()
        turn, box, conn = self.turn, self.inbox, self.conn
        if item not in (Expense.MODEL, Expense.DELIVERY):
            raise TurnRefused("Not a dispatchable expense")
        model = item == Expense.MODEL
        previous = "queued" if model or not turn.requires_model else "ready"
        current = "generating" if model else "sending"
        async with conn.transaction():
            if turn.notice is not None:
                if await box._notice(conn, turn.event, turn.notice) != (turn.route, turn.reply):
                    raise TurnRefused("Notice no longer authorized")
            elif await box.resolve(conn, turn.event) != turn.route:
                raise TurnRefused("Expired or changed authority")
            if (
                self.state != previous
                or (model and not turn.requires_model)
                or turn.quote.delivery != box.quote.delivery
                or turn.delivery_rate_micros != box.budget.delivery_rate_micros
                or turn.quote.overhead != box.quote.overhead
                or turn.quote.model != (box.quote.model if turn.requires_model else 0)
            ):
                raise TurnRefused("Expired or changed authority")
            if model:
                limit = await box.budget.provider_limit(conn)
                if (limit is None) != (box.sponsor_policy is None) or limit == 0:
                    raise TurnRefused("Sponsor policy and activated provider limit must match")
            items = [item]
            if previous == "queued" and turn.quote.overhead:
                items.insert(0, Expense.OVERHEAD)
            for expense in items:
                if not await box.budget.claim(
                    conn,
                    box.window,
                    self.operation,
                    turn.route.session.bytes,
                    expense,
                    turn.quote.amount(expense),
                    expires_at=turn.route.expires_at,
                ):
                    raise TurnRefused("Expense no longer authorized")
            if not await conn.fetchval(
                """
                UPDATE kestrel_private_inbox SET state=$3 WHERE operation=$1 AND state=$2 RETURNING TRUE
            """,
                self.operation,
                previous,
                current,
            ):
                raise TurnRefused("Turn already claimed")
            if Expense.OVERHEAD in items:
                await box.budget.reconcile(conn, self.operation, Expense.OVERHEAD, turn.quote.overhead)
        self.state = current

    def prepare_reply(self, text: str, *, buttons: list[ReplyButton] | None = None) -> PrivateReply:
        """Pass routing metadata only. Never echo private input into the outbound RPC."""
        incoming = _routing_only(self.turn.event)
        try:
            reply = PrivateReply(account=self.inbox.account, incoming=incoming, text=text, buttons=buttons)
            validate_host_ingress_payload(reply.model_dump(mode="json"))
        except (ValidationError, ProtocolError):
            raise TurnRefused("Reply exceeds the channel contract") from None
        return reply

    async def generated(self, text: str):
        if not self.turn.requires_model or not text.strip() or self.state != "generating":
            raise TurnRefused("No generated response")
        await self.finish_dispatch()
        self.prepare_reply(text)
        turn = self.turn.model_copy(update={"reply": text})
        async with self.conn.transaction():
            # A command or a local refusal can produce text without a model
            # call. Keep the ceiling held until actual usage is reconciled.
            if not await self.conn.fetchval(
                """
                UPDATE kestrel_private_inbox SET state='ready',sealed=$2
                WHERE operation=$1 AND state='generating' RETURNING TRUE
            """,
                self.operation,
                self.inbox._seal(self.operation, turn),
            ):
                raise TurnRefused("Session withdrawn")
        self.state, self.turn = "ready", turn

    def reply(self, media_notice: str) -> PrivateReply:
        if self.turn.notice and self.state == "queued" and self.turn.reply:
            text = self.turn.reply
        elif isinstance(self.turn.event, UnsupportedMedia) and self.state == "queued":
            text = media_notice
        elif self.state == "ready" and self.turn.reply:
            text = self.turn.reply
        else:
            raise TurnRefused("No reply ready")
        return self.prepare_reply(text)

    async def accepted(self, receipt: bytes):
        """Keep only the receipt digest. The agent owns the sole conversation transcript."""
        receipt = self.inbox.receipt_scope(receipt)
        if self.state != "sending":
            raise TurnRefused("No pending send")
        async with self.conn.transaction():
            await self.inbox.budget.record_pending(self.conn, self.operation, Expense.DELIVERY, receipt)
            await self.conn.execute(
                """
                UPDATE kestrel_private_inbox SET state='accepted',receipt=$2,session=NULL,sealed=NULL
                WHERE operation=$1 AND state='sending'
            """,
                self.operation,
                receipt,
            )
            await self.inbox.match_receipt(self.conn, receipt)
        self.state = "accepted"
