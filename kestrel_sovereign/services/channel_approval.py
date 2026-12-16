"""A single-use private channel response to a live native approval request."""

import asyncio
import hashlib
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta

from kestrel_sdk.channels.webhook import IncomingSelection, PrivateReply, ReplyButton
from kestrel_sdk.isolated_feature import ProtocolError
from kestrel_sdk.spending import CostCeiling, Expense
from kestrel_sdk.webhooks import WebhookOutcomeUnknown, WebhookRequestError

from ..features.security.approval_queue import (
    ApprovalQueue,
    ApprovalRequest,
    ApprovalStatus,
    ChannelListener,
)
from .private_channel import ChannelWork, PrivateInbox, TurnRefused


@dataclass(frozen=True, slots=True)
class ApprovalPolicy:
    describe: Callable[[ApprovalRequest], str | None]
    permit_label: str
    deny_label: str
    lifetime: timedelta
    poll_seconds: float

    def __post_init__(self):
        if not 0 < self.poll_seconds < self.lifetime.total_seconds():
            raise ValueError("Require a bounded decision window")


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode()).digest()


async def record_selection(box: PrivateInbox, conn, event: IncomingSelection, receipt: bytes) -> bool:
    """The verified callback may record a tap, never grant a permission directly."""
    receipt = box.receipt_scope(receipt)
    route = await box.resolve(conn, event)
    if route is None:
        return False
    # A callback may settle receipts in this same transaction. Match the
    # prompt worker's route -> campaign -> choice acquisition order.
    await box.budget.lock(conn)
    return bool(
        await conn.fetchval(
            """
        UPDATE kestrel_private_choices SET approved=($1=permit),selected_receipt=$5
        WHERE campaign=$2 AND account=$3 AND session=$4 AND (receipt=$5 OR receipt IS NULL)
          AND ($1=permit OR $1=deny) AND approved IS NULL AND expires_at>clock_timestamp()
          AND date_trunc('second',created_at)<=to_timestamp($6)
        RETURNING TRUE
    """,
            _digest(event.choice_id),
            box.budget.campaign,
            box.account,
            route.session,
            receipt,
            event.timestamp,
        )
    )


class ApprovalPrompt:
    """A separately billed message. Store only digests, never the action or button text."""

    def __init__(self, work: ChannelWork, policy: ApprovalPolicy, request: ApprovalRequest, description: str):
        self.work, self.policy, self.request = work, policy, request
        self.description = description
        self.operation = _digest(request.id)
        self.permit, self.deny = secrets.token_urlsafe(32), secrets.token_urlsafe(32)

    def reply(self, media_notice: str) -> PrivateReply:
        return self.work.prepare_reply(
            self.description,
            buttons=[
                ReplyButton(choice_id=self.permit, label=self.policy.permit_label),
                ReplyButton(choice_id=self.deny, label=self.policy.deny_label),
            ],
        )

    async def _check(self):
        work = self.work
        box, conn, turn = work.inbox, work.conn, work.turn
        if (
            work.state != "generating"
            or self.request.status is not ApprovalStatus.PENDING
            or self.policy.describe(self.request) != self.description
            or await box.resolve(conn, turn.event) != turn.route
        ):
            raise TurnRefused("Inactive approval")
        await box.budget.lock(conn)
        view = await box.budget.snapshot(conn)
        if view.window != box.window or not view.permits(await conn.fetchval("SELECT clock_timestamp()"), 0):
            raise TurnRefused("Inactive sponsor")

    async def claim(self, item: Expense):
        box, conn, turn = self.work.inbox, self.work.conn, self.work.turn
        self.work.require_dispatch_boundary()
        quote = CostCeiling(0, box.quote.delivery, box.quote.overhead)
        binding = turn.route.session.bytes
        async with conn.transaction():
            await self._check()
            if item is not Expense.DELIVERY or not await box.budget.reserve(
                conn, box.window, self.operation, binding, quote
            ):
                raise TurnRefused("Approval prompt not funded")
            for part in (Expense.OVERHEAD, Expense.DELIVERY):
                if quote.amount(part) and not await box.budget.claim(
                    conn,
                    box.window,
                    self.operation,
                    binding,
                    part,
                    quote.amount(part),
                    expires_at=turn.route.expires_at,
                ):
                    raise TurnRefused("Approval prompt expired")
            if quote.overhead:
                await box.budget.reconcile(conn, self.operation, Expense.OVERHEAD, quote.overhead)
            # The provider can deliver a tap before returning the acceptance
            # receipt. Stage the choices with the charge, but require both
            # receipts to agree before exposing a decision to the queue.
            await conn.execute(
                """
                INSERT INTO kestrel_private_choices
                    (operation,campaign,account,session,permit,deny,expires_at)
                VALUES ($1,$2,$3,$4,$5,$6,LEAST($7,$8,clock_timestamp()+$9::interval))
                """,
                self.operation, box.budget.campaign, box.account, turn.route.session,
                _digest(self.permit), _digest(self.deny), turn.route.expires_at,
                box.window.ends_at, self.policy.lifetime,
            )

    async def unsent(self):
        async with self.work.conn.transaction():
            await self.work.inbox.budget.reconcile(self.work.conn, self.operation, Expense.DELIVERY, 0)

    async def accepted(self, receipt: bytes):
        receipt = self.work.inbox.receipt_scope(receipt)
        box, conn = self.work.inbox, self.work.conn
        async with conn.transaction():
            await box.budget.record_pending(conn, self.operation, Expense.DELIVERY, receipt)
            await box.match_receipt(conn, receipt)
            await conn.execute(
                """
                UPDATE kestrel_private_choices SET receipt=$2,
                    approved=CASE WHEN selected_receipt=$2 THEN approved END
                WHERE operation=$1 AND receipt IS NULL
                """,
                self.operation, receipt,
            )

    async def wait(self, queue: ApprovalQueue):
        conn = self.work.conn
        while not self.request.resume_event.is_set():
            async with conn.transaction():
                await self._check()
                row = await conn.fetchrow(
                    """
                    SELECT approved FROM kestrel_private_choices WHERE operation=$1
                    AND receipt IS NOT NULL AND expires_at>clock_timestamp() FOR UPDATE
                """,
                    self.operation,
                )
                if row is None:
                    raise TurnRefused("Approval expired")
                decision = row["approved"]
                if decision is not None:
                    await self.remove()
            if decision is not None:
                if self.policy.describe(self.request) != self.description:
                    raise TurnRefused("Action changed")
                await queue.submit_channel_decision(self.request, decision)
                return
            try:
                await asyncio.wait_for(self.request.resume_event.wait(), self.policy.poll_seconds)
            except TimeoutError:
                continue

    async def remove(self):
        await self.work.conn.execute("DELETE FROM kestrel_private_choices WHERE operation=$1", self.operation)


def approval_listener(
    queue: ApprovalQueue, work: ChannelWork, send: Callable[[ApprovalPrompt], Awaitable[None]], policy: ApprovalPolicy
):
    """Share the native UI's waiter. A stale, withdrawn or interrupted offer cannot resume it."""
    serial = asyncio.Lock()

    async def notify(request: ApprovalRequest, notify_ui):
        eligible = (
            not request.once_only and not request.sovereign_once and request.native_action is None
            and request.audit_action == "tool_execution"
        )
        description = policy.describe(request) if eligible else None
        # Preserve a finite native deadline for an app-only request. An
        # otherwise unbounded waiter must not stall the entire channel.
        if not description and request.timeout_seconds is not None:
            await notify_ui(request)
            return
        try:
            seconds = policy.lifetime.total_seconds()
            if request.timeout_seconds is not None:
                seconds = min(seconds, request.timeout_seconds)
            async with asyncio.timeout(seconds):
                await notify_ui(request)
                if request.status is not ApprovalStatus.PENDING:
                    return
                if not description:
                    await request.resume_event.wait()
                    return
                async with serial:
                    if request.resume_event.is_set():
                        return
                    prompt = ApprovalPrompt(work, policy, request, description)
                    try:
                        await send(prompt)
                        await prompt.wait(queue)
                    finally:
                        # All pending prompts for a turn share one connection.
                        await prompt.remove()
        except (TimeoutError, TurnRefused, ProtocolError, WebhookOutcomeUnknown, WebhookRequestError, ConnectionError):
            if request.status is ApprovalStatus.PENDING and request.decision_operation is None:
                request.channel_retirement = "cancelled"
                queue.cancel_request(request.id)

    return ChannelListener(notify)
