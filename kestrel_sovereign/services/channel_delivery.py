"""Private feature formatting, host-owned credentials and exactly one dispatch attempt."""

import asyncio
import logging
import math
from collections.abc import Callable
from contextlib import asynccontextmanager
from time import monotonic

from kestrel_sdk.channels.webhook import (
    CHANNEL_ACCEPTED,
    CHANNEL_PREPARE,
    AcceptedReply,
    IncomingText,
)
from kestrel_sdk.isolated_feature import ProtocolError, SubprocessIsolatedFeatureClient
from kestrel_sdk.spending import Expense
from kestrel_sdk.webhooks import (
    WebhookOutcomeUnknown,
    WebhookRequestError,
    post_webhook_json,
)
from pydantic import SecretStr, ValidationError

from .channel_approval import ApprovalPrompt
from .private_channel import ChannelWork, PrivateInbox, TurnRefused


class ChannelSender:
    """The feature cannot choose the destination URL or obtain the bearer token."""

    def __init__(
        self,
        worker: SubprocessIsolatedFeatureClient,
        *,
        url: str,
        token: SecretStr,
        receipt_key: Callable[[str], bytes],
        media_notice: str,
        rpc_timeout: float = 10,
    ):
        if not math.isfinite(rpc_timeout) or rpc_timeout <= 0:
            raise ValueError("Positive finite RPC timeout required")
        self.rpc_timeout = rpc_timeout
        if not worker.client or not all(
            worker.client.supports_host_ingress_name(name) for name in (CHANNEL_PREPARE, CHANNEL_ACCEPTED)
        ):
            raise RuntimeError("Private reply support required")
        self.worker, self.url, self.token = worker, url, token
        self.receipt_key, self.media_notice = receipt_key, media_notice

    async def _rpc(self, name, payload):
        async with asyncio.timeout(self.rpc_timeout):
            return await self.worker.call_host_ingress(name, payload)

    async def prepare(self, work: ChannelWork | ApprovalPrompt) -> dict:
        reply = work.reply(self.media_notice)
        body = await self._rpc(CHANNEL_PREPARE, reply.model_dump(mode="json"))
        if not isinstance(body, dict) or not body:
            raise TurnRefused("Feature rejected reply")
        return body

    async def record(self, work: ChannelWork | ApprovalPrompt, response: dict):
        try:
            accepted = AcceptedReply.model_validate(await self._rpc(CHANNEL_ACCEPTED, response))
        except ValidationError:
            raise WebhookOutcomeUnknown("No private provider receipt") from None
        await work.accepted(self.receipt_key(accepted.message_id))

    async def send(self, work: ChannelWork | ApprovalPrompt):
        payload = await self.prepare(work)
        receipts = []
        claimed = False

        async def grant():
            nonlocal claimed
            await work.claim(Expense.DELIVERY)
            claimed = True

        try:
            status = await post_webhook_json(
                self.url,
                payload,
                bearer_token=self.token.get_secret_value(),
                before_dispatch=grant,
                on_accept=receipts.append,
            )
        except WebhookRequestError:
            if claimed:
                await work.unsent()
            raise
        if not 200 <= status < 300 or len(receipts) != 1:
            raise WebhookOutcomeUnknown("Private send not confirmed")
        await self.record(work, receipts[0])


async def dispatch_next(inbox: PrivateInbox, sender: ChannelSender, execution) -> bool:
    """Reconstruct only authorized work. Unknown effects retain their budget hold."""
    async with inbox.next() as work:
        if work is None:
            return False
        started = monotonic()
        outcome = "accepted"
        try:
            if work.state in ("generating", "sending"):
                raise TurnRefused("Unresolved claim after restart")
            async with execution(work) as generate:
                if isinstance(work.turn.event, IncomingText) and work.state == "queued":
                    await generate()
                await sender.send(work)
        except (
            TurnRefused,
            ProtocolError,
            WebhookRequestError,
            WebhookOutcomeUnknown,
            TimeoutError,
            ConnectionError,
        ) as error:
            if (
                work.state == "ready"
                # The SDK also reports transient DNS failures as request
                # errors. Only retry while there has been no delivery claim.
                and isinstance(error, (ProtocolError, TimeoutError, ConnectionError, WebhookRequestError))
                and await work.defer_preparation(sender.rpc_timeout)
            ):
                outcome = "deferred"
            else:
                outcome = "unknown" if work.state in ("generating", "sending") else "discarded"
                await work.discard()
        logging.getLogger(__name__).info(
            "Private channel turn outcome=%s duration_ms=%d", outcome, round((monotonic() - started) * 1000)
        )
        return True


@asynccontextmanager
async def serve_private_channel(
    inbox: PrivateInbox, sender: ChannelSender, execution, *, poll_seconds: float
):
    async def run():
        while True:
            if not await dispatch_next(inbox, sender, execution):
                await asyncio.sleep(poll_seconds)

    async with asyncio.TaskGroup() as tasks:
        task = tasks.create_task(run())
        try:
            yield
        finally:
            task.cancel()
