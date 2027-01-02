import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import timedelta
from uuid import uuid4

import anyio
import asyncpg
import pytest
from kestrel_sovereign.features.security.approval_queue import ChannelListener
from kestrel_sdk.channels.webhook import IncomingText, UnsupportedMedia
from kestrel_sdk.spending import CostCeiling, Expense

from kestrel_sovereign.execution_custody import execution_evidence_carriers
from kestrel_sovereign.services.private_channel import (
    DeliveryEvidence,
    PrivateInbox,
    PrivateRoute,
    TurnRefused,
)
from kestrel_sovereign.services.sponsor_budget import BudgetConflict, SponsorBudget
from tests.integration import test_sponsor_budget
from tests.shared.approval_deciders import SOVEREIGN_DECIDER

ledger = test_sponsor_budget.ledger
native_pg = test_sponsor_budget.native_pg

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture
async def channel(ledger):
    pool, budget, window = ledger
    async with pool.acquire() as conn, conn.transaction():
        await PrivateInbox.install(conn)
        await conn.execute("CREATE TABLE bindings (peer TEXT PRIMARY KEY, session UUID, generation INT)")
        for peer in ("one", "two"):
            await conn.execute("INSERT INTO bindings VALUES ($1,$2,1)", peer, uuid4())

    async def resolve(conn, event):
        row = await conn.fetchrow("SELECT * FROM bindings WHERE peer=$1 FOR SHARE", event.peer)
        if row:
            return PrivateRoute(
                owner=event.peer,
                companion=event.peer,
                did="did:test:" + event.peer,
                session=row["session"],
                conversation_id=row["session"],
                generation=row["generation"],
                expires_at=window.ends_at,
            )

    key = os.urandom(32)

    def restart(policy=None, *, rate=None, confirm=False, poll_pool=None):
        async def notice(conn, event, kind):
            assert isinstance(event, IncomingText) and event.text == "[redacted]"
            route = await resolve(conn, event)
            if kind == "welcome" and route:
                return route, "Welcome"

        return PrivateInbox(
            pool=pool if poll_pool is None else poll_pool,
            account="channel",
            sponsor_policy=policy,
            key=key,
            resolve=resolve,
            resolve_notice=notice if confirm else None,
            quote=CostCeiling(100, 20, 5),
            window=window,
            budget=budget if rate is None else SponsorBudget(budget.campaign, delivery_rate_micros=rate),
        )

    return restart


async def test_control_notice_one_delivery_without_inference(channel):
    from asyncio import gather

    from kestrel_sovereign.services.channel_runtime import generate_private_reply
    from kestrel_sovereign.services.private_channel import DeliveryNotice

    box = channel(confirm=True)
    operation = b"n" * 32
    incoming = IncomingText(
        peer="one", timestamp=1, message_id="private", text="private command"
    )
    notice = DeliveryNotice(kind="welcome", expires_at=box.window.ends_at)

    async def accept():
        async with box.pool.acquire() as conn, conn.transaction():
            return await box.observe(conn, operation) and await box.enqueue(
                conn, operation, incoming, notice=notice
            )

    assert sorted(await gather(accept(), accept())) == [False, True]
    async with box.next() as work:
        assert work.turn.quote == CostCeiling(0, 20, 5)
        assert "private command" not in work.turn.model_dump_json()
        assert not work.turn.requires_model
        assert work.reply("not media").text == "Welcome"
        with pytest.raises(TurnRefused, match="No private text turn"):
            await generate_private_reply(work, None, channel="synthetic")
        with pytest.raises(TurnRefused):
            await work.claim(Expense.MODEL)
        with pytest.raises(TurnRefused):
            await work.generated("replacement")
    async with channel().next() as work:
        with pytest.raises(TurnRefused):
            await work.claim(Expense.DELIVERY)
    async with channel(confirm=True).next() as work:
        await work.claim(Expense.DELIVERY)
        await work.accepted(b"once")
        async with work.conn.transaction():
            assert await box.delivered(work.conn, b"once")
            assert not await box.delivered(work.conn, b"once")
            snapshot = await box.budget.snapshot(work.conn)
            assert (snapshot.held, snapshot.committed) == (0, 25)
            assert not await work.conn.fetchval(
                "SELECT count(*) FROM kestrel_sponsor_expenses WHERE component='model'"
            )


async def test_control_notice_keeps_first_real_turn_in_order(channel):
    from kestrel_sovereign.services.private_channel import DeliveryNotice

    box = channel(confirm=True)
    info = {"peer": "one", "timestamp": 1, "message_id": "m"}
    text = IncomingText(**info, text="private command")
    notice = DeliveryNotice(kind="welcome", expires_at=box.window.ends_at)
    async with box.pool.acquire() as conn, conn.transaction():
        for key, event, request in [
            (b"a", UnsupportedMedia(**info), notice),
            (b"b", text, notice.model_copy(update={"kind": "unknown"})),
        ]:
            assert await box.observe(conn, key * 32)
            assert not await box.enqueue(conn, key * 32, event, notice=request)
        assert await box.observe(conn, b"c" * 32)
        assert await box.enqueue(conn, b"c" * 32, text, notice=notice)
    assert await submit(box, b"d", "one")
    async with box.next() as first:
        assert first.reply("unused").text == "Welcome"
        async with channel(confirm=True).next() as blocked:
            assert blocked is None
        await first.claim(Expense.DELIVERY)
        await first.accepted(b"receipt")
    async with channel(confirm=True).next() as second:
        assert second.turn.route.session == first.turn.route.session
        assert second.turn.requires_model and second.turn.event.text == "private-one"
        await second.claim(Expense.MODEL)
        await second.generated("Hello")
        assert second.reply("unused").text == "Hello"


@pytest.mark.parametrize("loss", ["generation", "pause", "withdrawal", "expiry"])
async def test_control_notice_refuses_changed_authority(channel, loss):
    from datetime import UTC, datetime, timedelta

    from kestrel_sovereign.services.private_channel import DeliveryNotice

    box = channel(confirm=True)
    operation = b"n" * 32
    event = IncomingText(peer="one", timestamp=1, message_id="m", text="sensitive")
    expiry = datetime.now(UTC) + timedelta(seconds=1) if loss == "expiry" else box.window.ends_at
    async with box.pool.acquire() as conn, conn.transaction():
        assert await box.observe(conn, operation)
        assert await box.enqueue(
            conn, operation, event, notice=DeliveryNotice(kind="welcome", expires_at=expiry)
        )
    async with box.next() as work:
        assert work.reply("media").text == "Welcome"
        async with box.pool.acquire() as conn, conn.transaction():
            if loss == "generation":
                await conn.execute("UPDATE bindings SET generation=2")
            elif loss == "pause":
                await box.budget.pause(conn)
            elif loss == "withdrawal":
                await box.forget(conn, work.turn.route.session)
            else:
                await conn.execute("SELECT pg_sleep_until($1)", expiry)
        with pytest.raises(TurnRefused):
            await work.claim(Expense.DELIVERY)
        await work.discard()
        status = await box.budget.snapshot(work.conn)
        assert status.held == status.committed == 0


async def submit(box, key, peer, media=False):
    operation = key * 32
    event = {"message_id": key.hex(), "peer": peer, "timestamp": 1}
    msg = UnsupportedMedia(**event) if media else IncomingText(**event, text="private-" + peer)
    async with box.pool.acquire() as conn, conn.transaction():
        if not await box.observe(conn, operation):
            return False
        return await box.enqueue(conn, operation, msg)


@pytest.fixture
async def selected_channel(channel, native_pg):
    _, _, schema = native_pg
    async with asyncpg.create_pool(
        os.environ["TEST_POSTGRES_URL"], min_size=0, max_size=3,
        server_settings={"search_path": schema},
    ) as pool:
        # Advisory locks span the database, even across isolated schemas.
        worker_key = f"test:private-inbox:{schema}"
        yield channel(poll_pool=pool), channel(poll_pool=pool), worker_key


@asynccontextmanager
async def _worker_fence(conn, worker_key):
    assert await conn.fetchval(
        "SELECT pg_try_advisory_lock_shared(hashtextextended($1,0))", worker_key
    )
    try:
        yield
    finally:
        assert await conn.fetchval(
            "SELECT pg_advisory_unlock_shared(hashtextextended($1,0))", worker_key
        )


async def _assert_poll_fences(
    pool, worker_pid, session, worker_key, *, policy_held, conversation_held
):
    # In a three-slot pool, two unrelated clients can check out concurrently.
    async with pool.acquire(timeout=3) as operator, pool.acquire(timeout=3) as other:
        assert len({worker_pid, operator.get_server_pid(), other.get_server_pid()}) == 3
        async with operator.transaction():
            for key, held in ((worker_key, policy_held), (str(session), conversation_held)):
                acquired = await operator.fetchval(
                    "SELECT pg_try_advisory_xact_lock(hashtextextended($1,0))", key
                )
                assert acquired is not held


async def test_same_connection_selection_fences_full_private_poll(selected_channel):
    original, replacement, worker_key = selected_channel
    pool = original.pool
    seen = []
    assert await submit(original, b"a", "one", media=True)
    await pool.execute(
        "INSERT INTO kestrel_private_evidence(receipt,observed_at) "
        "VALUES ('expired',clock_timestamp()-interval '31 days')"
    )

    @asynccontextmanager
    async def select(conn):
        async with _worker_fence(conn, worker_key):
            seen.append(conn)
            assert await conn.fetchval("SELECT count(*) FROM kestrel_private_evidence") == 1
            yield replacement
            assert await conn.fetchval("SELECT state FROM kestrel_private_inbox") == "accepted"
            await _assert_poll_fences(
                pool, conn.get_server_pid(), session, worker_key, policy_held=True, conversation_held=False
            )

    async with original.next(select=select) as work:
        assert work.conn is seen[0] and work.inbox is replacement
        pid, session = work.conn.get_server_pid(), work.turn.route.session
        assert not work.conn.is_in_transaction()
        assert await work.conn.fetchval("SELECT count(*) FROM kestrel_private_evidence") == 0
        await _assert_poll_fences(pool, pid, session, worker_key, policy_held=True, conversation_held=True)
        await work.claim(Expense.DELIVERY)
        assert not work.conn.is_in_transaction()
        await _assert_poll_fences(pool, pid, session, worker_key, policy_held=True, conversation_held=True)
        await work.accepted(b"test-receipt")
        await _assert_poll_fences(pool, pid, session, worker_key, policy_held=True, conversation_held=True)
    async with pool.acquire(timeout=3) as conn:
        await _assert_poll_fences(
            pool, conn.get_server_pid(), session, worker_key, policy_held=False, conversation_held=False
        )
        async with conn.transaction():
            assert await replacement.delivered(conn, b"test-receipt")
    async with original.next() as work:
        assert work is None


@pytest.mark.parametrize("selection", ["idle", "non-inbox", "pool", "account", "campaign", "window", "transaction"])
async def test_selector_refusal_and_idle_never_access_queue(selected_channel, channel, selection):
    original, replacement, worker_key = selected_channel
    await submit(original, b"a", "one")
    await original.pool.execute(
        "INSERT INTO kestrel_private_evidence(receipt,observed_at) "
        "VALUES ('expired',clock_timestamp()-interval '31 days')"
    )
    choice = replacement
    if selection == "non-inbox":
        choice = object()
    elif selection == "pool":
        choice = channel()
    elif selection == "account":
        replacement.account = "different-account"
    elif selection == "campaign":
        replacement.budget = SponsorBudget("another-campaign")
    elif selection == "window":
        replacement.window = replace(replacement.window, ends_at=replacement.window.ends_at - timedelta(days=1))
    elif selection == "idle":
        choice = None

    @asynccontextmanager
    async def select(conn):
        async with _worker_fence(conn, worker_key):
            if selection == "transaction":
                async with conn.transaction():
                    yield choice
            else:
                yield choice

    if selection == "idle":
        async with original.next(select=select) as work:
            assert work is None
    else:
        error, message = (
            (RuntimeError, "transaction open")
            if selection == "transaction" else (ValueError, "different scope")
        )
        with pytest.raises(error, match=message):
            async with original.next(select=select):
                pytest.fail("The invalid selector yielded work")

    async with original.pool.acquire() as conn, conn.transaction():
        assert await conn.fetchval("SELECT count(*) FROM kestrel_private_evidence") == 1
        assert await conn.fetchval("SELECT state FROM kestrel_private_inbox") == "queued"
        assert await conn.fetchval(
            "SELECT pg_try_advisory_xact_lock(hashtextextended($1,0))", worker_key
        )


async def test_cancelled_selector_entry_releases_campaign_fence(selected_channel):
    original, replacement, worker_key = selected_channel
    entered = asyncio.Event()
    wait_for_exit = asyncio.Event()

    @asynccontextmanager
    async def select(conn):
        async with _worker_fence(conn, worker_key):
            entered.set()
            await wait_for_exit.wait()
            yield replacement

    async def poll():
        async with original.next(select=select):
            pytest.fail("Cancellation during selection must not start a poll")

    async with asyncio.TaskGroup() as tasks:
        task = tasks.create_task(poll())
        try:
            await asyncio.wait_for(entered.wait(), 3)
        finally:
            task.cancel()
    assert task.cancelled()
    async with original.pool.acquire() as conn, conn.transaction():
        assert await conn.fetchval(
            "SELECT pg_try_advisory_xact_lock(hashtextextended($1,0))", worker_key
        )


@pytest.mark.parametrize(
    ("expense", "claimed_state", "held_micros"),
    [(Expense.MODEL, "generating", 100), (Expense.DELIVERY, "sending", 20)],
)
async def test_repeated_poll_cancellation_joins_borrower_before_unlock(
    selected_channel, expense, claimed_state, held_micros
):
    original, replacement, worker_key = selected_channel
    pool = original.pool
    assert await submit(original, b"a", "one", media=expense is Expense.DELIVERY)
    claimed = asyncio.Event()
    borrowed, release, exiting = asyncio.Event(), asyncio.Event(), asyncio.Event()
    dispatch = []

    @asynccontextmanager
    async def select(conn):
        async with _worker_fence(conn, worker_key):
            yield replacement
            pytest.fail("Cancellation was suppressed")

    async def poll():
        async with original.next(select=select) as work:
            await work.claim(expense)
            dispatch.append((work, work.conn.get_server_pid(), work.turn.route.session))
            claimed.set()
            try:
                await release.wait()
            finally:
                exiting.set()

    async def borrow(work):
        async with work.dispatch_transaction() as conn:
            borrowed.set()
            await release.wait()
            assert await conn.fetchval("SELECT state FROM kestrel_private_inbox") == claimed_state

    async with asyncio.TaskGroup() as tasks:
        poll_task = tasks.create_task(poll())
        try:
            async with asyncio.timeout(3):
                await claimed.wait()
                (work, pid, session), = dispatch
                borrower = tasks.create_task(borrow(work))
                await borrowed.wait()
                poll_task.cancel("body")
                await exiting.wait()
                poll_task.cancel("drain")
                await asyncio.sleep(0)
                assert not poll_task.done()
                await _assert_poll_fences(
                    pool, pid, session, worker_key, policy_held=True, conversation_held=True
                )
        finally:
            release.set()
    assert borrower.done() and poll_task.cancelled()
    with pytest.raises(asyncio.CancelledError) as raised:
        await poll_task
    assert {str(exc) for exc in execution_evidence_carriers(raised.value)} >= {"body", "drain"}
    async with pool.acquire(timeout=3) as conn:
        await _assert_poll_fences(
            pool, conn.get_server_pid(), session, worker_key, policy_held=False, conversation_held=False
        )
    async with replacement.next() as work:
        assert work.state == claimed_state
        with pytest.raises(TurnRefused):
            await work.claim(expense)
        await work.discard()
        assert await work.conn.fetchval("SELECT state FROM kestrel_private_inbox") == "unknown"
        assert (await replacement.budget.snapshot(work.conn)).held == held_micros


@pytest.mark.parametrize("cancel_scope", [False, True])
async def test_dispatch_drain_shields_scope_and_retains_direct_cancellations(channel, cancel_scope):
    box = channel()
    assert await submit(box, b"a", "one")
    draining = asyncio.Event()

    async def drain(work):
        with anyio.CancelScope() as scope:
            if cancel_scope:
                scope.cancel()
            draining.set()
            await work.finish_dispatch()

    async with box.next() as work, asyncio.timeout(3):
        await work.claim(Expense.MODEL)
        async with work.dispatch_transaction():
            closer = asyncio.create_task(drain(work))
            await draining.wait()
            # A level-triggered scope must not cancel and requeue the
            # lock waiter at every checkpoint while a borrower is active.
            for _ in range(4):
                await asyncio.sleep(0)
            scoped_requests = closer.cancelling()
            for reason in ("first", "second"):
                closer.cancel(reason)
                await asyncio.sleep(0)
            assert not closer.done()
        with pytest.raises(asyncio.CancelledError) as raised:
            await closer
        assert scoped_requests == 0
        evidence = execution_evidence_carriers(raised.value)
        assert {str(exc) for exc in evidence} >= {"first", "second"}
        with pytest.raises(TurnRefused):
            async with work.dispatch_connection():
                pytest.fail("Dispatch reopened after cancellation")


async def test_cancelled_scope_finishes_selector_exit_after_drain(selected_channel):
    original, replacement, worker_key = selected_channel
    assert await submit(original, b"a", "one")
    borrowed = asyncio.Event()
    exiting = asyncio.Event()
    released = asyncio.Event()
    ready = asyncio.get_running_loop().create_future()

    @asynccontextmanager
    async def select(conn):
        try:
            async with _worker_fence(conn, worker_key):
                yield replacement
        finally:
            await asyncio.sleep(0)
            released.set()

    async def poll():
        with anyio.CancelScope() as scope:
            async with original.next(select=select) as work:
                await work.claim(Expense.MODEL)
                ready.set_result((scope, work))
                await borrowed.wait()
                exiting.set()

    async with asyncio.timeout(3):
        task = asyncio.create_task(poll())
        scope, work = await ready
        async with work.dispatch_transaction():
            borrowed.set()
            await exiting.wait()
            scope.cancel()
            task.cancel("during drain")
            await asyncio.sleep(0)
            assert not released.is_set() and not task.done()
        with pytest.raises(asyncio.CancelledError) as raised:
            await task
        assert released.is_set()
        assert "during drain" in {str(exc) for exc in execution_evidence_carriers(raised.value)}
        assert original.pool.get_idle_size() == original.pool.get_size()


async def test_replay_restart_and_late_receipt_do_not_duplicate_agent_history(channel):
    box = channel()
    assert not await submit(box, b"x", "missing")
    assert not await submit(box, b"x", "one")
    assert await submit(box, b"a", "one")
    assert not await submit(channel(), b"a", "one")
    assert b"private-one" not in await box.pool.fetchval(
        "SELECT sealed FROM kestrel_private_inbox WHERE session IS NOT NULL"
    )
    async with box.next() as work:
        async with channel().next() as blocked:
            assert blocked is None
        route = work.turn.route
        await work.claim(Expense.MODEL)
        await work.generated("resposta")
    cold = channel()
    async with cold.next() as saved:
        assert saved.reply("notice").incoming.peer == "one"
        assert saved.reply("notice").text == "resposta"
        with pytest.raises(TurnRefused):
            await saved.claim(Expense.MODEL)
        await saved.claim(Expense.DELIVERY)
        await saved.accepted(b"receipt")
        assert await saved.conn.fetchval(
            "SELECT sealed IS NULL FROM kestrel_private_inbox WHERE operation=$1", saved.operation
        )
        async with saved.conn.transaction():
            assert await cold.delivered(saved.conn, b"receipt")
            assert not await cold.delivered(saved.conn, b"receipt")
        assert await saved.conn.fetchval(
            "SELECT receipt IS NULL FROM kestrel_private_inbox WHERE operation=$1", saved.operation
        )
    assert await submit(cold, b"b", "two")
    async with cold.next() as work:
        assert work.turn.route.conversation_id != route.conversation_id
        async with work.conn.transaction():
            await cold.forget(work.conn, route.session)
        assert work.turn.route.owner == "two"
        await work.conn.execute("UPDATE bindings SET generation=generation+1")
        with pytest.raises(TurnRefused):
            await work.claim(Expense.MODEL)
        await work.discard()
        state = await cold.budget.snapshot(work.conn)
        assert state.committed == 25 and state.held == 100
        async with work.conn.transaction():
            assert await cold.budget.reconcile(work.conn, b"a" * 32, Expense.MODEL, 0)
        state = await cold.budget.snapshot(work.conn)
        assert state.committed == 25 and not state.held


async def test_media_early_receipt_and_ambiguous_claim(channel):
    box = channel()
    assert await submit(box, b"a", "one", media=True)
    async with box.next() as work:
        assert work.reply("texto").text == "texto"
        with pytest.raises(TurnRefused):
            await work.claim(Expense.MODEL)
        await work.claim(Expense.DELIVERY)
        async with work.conn.transaction():
            assert not await box.delivered(work.conn, b"early")
        await work.accepted(b"early")
        assert (await box.budget.snapshot(work.conn)).committed == 25
    assert await submit(box, b"b", "one")
    async with box.next() as work:
        await work.claim(Expense.MODEL)
        await work.generated("oi")
        await work.claim(Expense.DELIVERY)
    async with channel().next() as interrupted:
        with pytest.raises(TurnRefused):
            await interrupted.claim(Expense.DELIVERY)
        await interrupted.discard()
        assert (await box.budget.snapshot(interrupted.conn)).held == 120
    async with box.next() as work:
        assert work is None


@pytest.mark.parametrize("rate", [0, 7])
@pytest.mark.parametrize("early", [False, True])
async def test_confirmed_delivery_rate_keeps_the_hold_until_matching_evidence(channel, rate, early):
    box = channel(rate=rate)
    assert await submit(box, b"a", "one", media=True)
    async with box.next() as work:
        assert work.turn.model_dump()["delivery_rate_micros"] == rate
        await work.claim(Expense.DELIVERY)
        with pytest.raises(TurnRefused):
            await work.claim(Expense.DELIVERY)
        if early:
            async with work.conn.transaction():
                assert not await box.delivered(work.conn, b"receipt")
        reserved = await box.budget.snapshot(work.conn)
        assert (reserved.held, reserved.committed) == (20, 5)
        await work.accepted(b"receipt")
    # A receipt-only worker need not know which rate applied at dispatch.
    cold = channel()
    async with box.pool.acquire() as conn, conn.transaction():
        if not early:
            assert not await cold.delivered(conn, b"wrong")
            assert (await box.budget.snapshot(conn)).held == 20
            assert await cold.delivered(conn, b"receipt")
        assert not await cold.delivered(conn, b"receipt")
        status = await box.budget.snapshot(conn)
        assert (status.held, status.committed) == (0, 5 + rate)
        assert await conn.fetchval("SELECT state FROM kestrel_private_inbox") == "delivered"
        assert await box.budget.audit_statement(
            conn, fixed_micros=0,
            charges={(b"a" * 32, Expense.DELIVERY): rate, (b"a" * 32, Expense.OVERHEAD): 5},
        )
        with pytest.raises(BudgetConflict, match="Conflicting settlement"):
            await box.budget.reconcile(conn, b"a" * 32, Expense.DELIVERY, 20)
        assert not await box.budget.audit_statement(
            conn, fixed_micros=0,
            charges={(b"a" * 32, Expense.DELIVERY): 20, (b"a" * 32, Expense.OVERHEAD): 5},
        )
        assert (await box.budget.snapshot(conn)).paused


async def test_explicit_rate_requires_valid_bounds_and_cannot_reprice_paid_work(channel):
    for rate in (-1, False, 21):
        with pytest.raises(ValueError):
            channel(rate=rate)
    box = channel()
    assert await submit(box, b"a", "one", media=True)
    free = channel(rate=0)
    async with free.next() as work:
        # Existing paid turns remain readable by a prior host on rollback.
        assert "delivery_rate_micros" not in work.turn.model_dump()
        with pytest.raises(TurnRefused):
            await work.claim(Expense.DELIVERY)
    async with box.next() as work:
        await work.claim(Expense.DELIVERY)
        await work.accepted(b"receipt")
        async with work.conn.transaction():
            assert await free.delivered(work.conn, b"receipt")
            assert not await box.delivered(work.conn, b"receipt")
            assert (await box.budget.snapshot(work.conn)).committed == 25


async def test_discard_releases_only_unclaimed_after_offline_deletion(channel):
    box = channel()
    assert await submit(box, b"a", "one")
    assert await submit(box, b"b", "two")
    await box.pool.execute(
        "UPDATE kestrel_private_inbox SET state='discarded',session=NULL,sealed=NULL WHERE operation=$1",
        b"a" * 32,
    )
    async with box.next() as work:
        assert work.turn.route.owner == "two"
        assert (await box.budget.snapshot(work.conn)).held == 125
        await work.claim(Expense.MODEL)
        await work.generated("Oi")
        async with work.conn.transaction():
            await box.budget.pause(work.conn)
        with pytest.raises(TurnRefused):
            await work.claim(Expense.DELIVERY)
        await work.discard()
        view = await box.budget.snapshot(work.conn)
        assert view.committed == 5 and view.held == 100 and view.paused


async def test_rollback_and_erasure_after_acceptance(channel):
    box = channel()
    with pytest.raises(TurnRefused):
        async with box.pool.acquire() as conn, conn.transaction():
            assert await box.observe(conn, b"a" * 32)
            raise TurnRefused("aborted before ack")
    for key in (b"a", b"b", b"c"):
        assert await submit(box, key, "one")
        async with box.next() as work:
            await work.claim(Expense.MODEL)
            await work.generated(key.hex())
            await work.claim(Expense.DELIVERY)
            await work.accepted(key)
            async with work.conn.transaction():
                assert await box.delivered(work.conn, key)
    assert not await box.pool.fetchval("SELECT COUNT(*) FROM kestrel_private_inbox WHERE sealed IS NOT NULL")
    assert not await submit(box, b"a", "one")


@pytest.mark.parametrize("approve", [True, False])
@pytest.mark.parametrize("early", [None, b"receipt", b"wrong"])
@pytest.mark.parametrize("rate", [None, 0])
async def test_single_use_prompt_is_bound_to_owner_receipt_and_live_queue(channel, approve, early, rate):
    import time
    from datetime import timedelta

    from kestrel_sdk.channels.webhook import IncomingSelection

    from kestrel_sovereign.features.security.approval_queue import ApprovalQueue
    from kestrel_sovereign.services.channel_approval import (
        ApprovalPolicy,
        ApprovalPrompt,
        record_selection,
    )

    box = channel(rate=rate)
    queue = ApprovalQueue()
    policy = ApprovalPolicy(lambda req: req.tool_name, "Once", "Deny", timedelta(seconds=30), 0.05)
    assert await submit(box, b"a", "one")
    async with box.next() as work:
        await work.claim(Expense.MODEL)

        async def notify(request):
            assert not await queue.submit_decision(request.id, True, "always", operator_caller=SOVEREIGN_DECIDER)
            prompt = ApprovalPrompt(work, policy, request, request.tool_name)
            reply = prompt.reply("")
            await prompt.claim(Expense.DELIVERY)
            with pytest.raises(TurnRefused):
                await prompt.claim(Expense.DELIVERY)
            assert (await box.budget.snapshot(work.conn)).remaining == box.window.limit_micros - 150

            async def select(peer, receipt, index):
                event = IncomingSelection(
                    message_id=uuid4().hex,
                    peer=peer,
                    timestamp=int(time.time()),
                    in_reply_to="original",
                    choice_id=reply.buttons[index].choice_id,
                )
                replica = channel(rate=rate)
                async with replica.pool.acquire() as conn, conn.transaction():
                    selected = await record_selection(replica, conn, event, receipt)
                    assert await conn.fetchval(
                        "SELECT EXISTS(SELECT FROM pg_locks WHERE pid=pg_backend_pid() "
                        "AND relation='kestrel_sponsor_budgets'::regclass AND mode='RowShareLock')"
                    )
                    return selected

            if early:
                assert not await select("two", early, 0)
                assert await select("one", early, 0 if approve else 1)
                assert not request.resume_event.is_set()
            await prompt.accepted(b"receipt")
            assert await work.conn.fetchval("SELECT count(*) FROM kestrel_private_choices") == 1
            assert not await select("two", b"receipt", 0)
            assert not await select("one", b"wrong", 0)
            assert await select("one", b"receipt", 0 if approve else 1) is (early != b"receipt")
            assert not await select("one", b"receipt", 1 if approve else 0)
            await prompt.wait(queue)
            assert not await select("one", b"receipt", 0)
            async with work.conn.transaction():
                assert await DeliveryEvidence(box.budget, box.account).delivered(work.conn, b"receipt")
                assert not await box.delivered(work.conn, b"receipt")
            assert (await box.budget.snapshot(work.conn)).committed == (30 if rate is None else 10)

        with queue.channel_approvals(ChannelListener(notify, 5)):
            result = await queue.request_approval("TaskFeature", "list_my_tasks", {}, timeout=5)
        assert result == (approve, "once" if approve else "user_denied")
        assert not queue.pending_requests


async def test_sponsor_pause_and_expiry_cannot_resume_a_channel_action(channel):
    from datetime import timedelta

    from kestrel_sovereign.features.security.approval_queue import ApprovalQueue
    from kestrel_sovereign.services.channel_approval import (
        ApprovalPolicy,
        ApprovalPrompt,
    )

    box = channel()
    queue = ApprovalQueue()
    policy = ApprovalPolicy(lambda req: req.tool_name, "Once", "Deny", timedelta(seconds=10), 0.01)
    assert await submit(box, b"a", "one")
    async with box.next() as work:
        await work.claim(Expense.MODEL)

        async def notify(request):
            prompt = ApprovalPrompt(work, policy, request, request.tool_name)
            await prompt.claim(Expense.DELIVERY)
            await prompt.accepted(b"expired")
            await work.conn.execute(
                "UPDATE kestrel_private_choices SET approved=TRUE, expires_at=clock_timestamp()"
            )
            with pytest.raises(TurnRefused, match="expired"):
                await prompt.wait(queue)
            async with work.conn.transaction():
                await box.budget.pause(work.conn)
            with pytest.raises(TurnRefused, match="Inactive sponsor"):
                await prompt.wait(queue)
            queue.cancel_request(request.id)

        with queue.channel_approvals(ChannelListener(notify, 5)):
            assert await queue.request_approval("TaskFeature", "list_my_tasks", {}) == (False, "cancelled")


async def test_paid_work_refuses_nested_transactions_and_oversized_replies(channel):
    box = channel()
    assert await submit(box, b"a", "one")
    async with box.next() as work:
        async with work.conn.transaction():
            with pytest.raises(TurnRefused, match="transaction"):
                await work.claim(Expense.MODEL)
        await work.claim(Expense.MODEL)
        with pytest.raises(TurnRefused):
            await work.generated("z" * 16385)
        with pytest.raises(TurnRefused):
            await work.generated("あ" * 12000)
        await work.discard()
        assert (await box.budget.snapshot(work.conn)).held == 100


async def test_reply_fits_rpc_without_echoing_inbound_message(channel):
    from kestrel_sdk.isolated_feature.protocol import validate_host_ingress_payload

    box = channel()
    event = IncomingText(message_id="a", peer="one", timestamp=1, text="あ" * 9000)
    async with box.pool.acquire() as conn, conn.transaction():
        assert await box.observe(conn, b"a" * 32)
        assert await box.enqueue(conn, b"a" * 32, event)
    async with box.next() as work:
        await work.claim(Expense.MODEL)
        await work.generated("あ" * 2000)
        reply = work.reply("notice")
        validate_host_ingress_payload(reply.model_dump(mode="json"))
        assert reply.incoming.text != event.text
        assert reply.text == "あ" * 2000


async def test_no_delivery_claim_after_definitive_connection_failure(channel):
    box = channel()
    assert await submit(box, b"d", "one", media=True)
    async with box.next() as work:
        await work.claim(Expense.DELIVERY)
        await work.unsent()
        await work.discard()
        view = await box.budget.snapshot(work.conn)
        assert view.held == 0 and view.committed == 5


async def test_worker_without_reply_ingress_retires_pending_prompt(channel):
    import asyncio
    from datetime import timedelta

    from kestrel_sdk.channels.webhook import CHANNEL_PREPARE
    from kestrel_sdk.isolated_feature import IsolatedFeatureService

    from kestrel_sovereign.features.security.approval_queue import ApprovalQueue
    from kestrel_sovereign.services.channel_approval import ApprovalPolicy, approval_listener

    service = IsolatedFeatureService(name="no-replies", version="1")

    async def prepare(prompt):
        await service.call_host_ingress(CHANNEL_PREPARE, prompt.reply("").model_dump(mode="json"))

    box = channel()
    assert await submit(box, b"a", "one")
    async with box.next() as work:
        await work.claim(Expense.MODEL)
        queue = ApprovalQueue()
        policy = ApprovalPolicy(lambda req: req.tool_name, "Once", "Deny", timedelta(seconds=2), 0.1)
        with queue.channel_approvals(approval_listener(queue, work, prepare, policy)):
            decisions = await asyncio.gather(
                queue.request_approval("TaskFeature", "list_my_tasks", {}),
                queue.request_approval("MemoryFeature", "recall_recent", {}),
            )
            assert decisions == [(False, "cancelled"), (False, "cancelled")]
        assert not queue.pending_requests
        assert await work.conn.fetchval("SELECT count(*) FROM kestrel_private_choices") == 0


async def test_receipts_cannot_jump_between_accounts(channel):
    box = channel()
    other = channel()
    other.account = "another-channel"
    assert await submit(box, b"r", "one", media=True)
    async with box.next() as work:
        async with work.conn.transaction():
            assert not await other.delivered(work.conn, b"shared")
        await work.claim(Expense.DELIVERY)
        await work.accepted(b"shared")
        assert work.state == "accepted"
        assert (await box.budget.snapshot(work.conn)).held == 20
        async with work.conn.transaction():
            assert not await other.delivered(work.conn, b"shared")
            assert await box.delivered(work.conn, b"shared")


async def test_unmatched_evidence_expires_without_releasing_uncertain_spend(channel):
    box = channel()
    assert await submit(box, b"x", "one", media=True)
    async with box.next() as work:
        await work.claim(Expense.DELIVERY)
        async with work.conn.transaction():
            assert not await box.delivered(work.conn, b"unknown")
            await work.conn.execute(
                "UPDATE kestrel_private_evidence SET observed_at=clock_timestamp()-interval '31 days'"
            )
        await box._reap(work.conn)
        assert not await work.conn.fetchval("SELECT COUNT(*) FROM kestrel_private_evidence")
        assert (await box.budget.snapshot(work.conn)).held == 20


@pytest.mark.parametrize("failure", ["worker_timeout", "transport_preflight"])
async def test_preparation_failure_preserves_reply_and_fifo_across_restart(channel, failure):
    import asyncio
    from contextlib import nullcontext

    from kestrel_sdk.channels.webhook import CHANNEL_ACCEPTED, CHANNEL_PREPARE
    from kestrel_sdk.isolated_feature import (
        IsolatedFeatureClient, IsolatedFeatureService, SubprocessIsolatedFeatureClient,
    )
    from pydantic import SecretStr

    from kestrel_sovereign.services.channel_delivery import ChannelSender, dispatch_next
    from tests.integration.test_isolated_feature_config_transition import _QueueReader, _QueueWriter

    box = channel()
    assert await submit(box, b"a", "one")
    assert await submit(box, b"b", "one")
    assert await submit(box, b"c", "two")
    async with box.next() as work:
        await work.claim(Expense.MODEL)
        await work.generated("resposta")
        before = await box.budget.snapshot(work.conn)

    service = IsolatedFeatureService(name="channel", version="1")
    blocked = asyncio.Event()

    async def wait_for_release(payload):
        if failure == "worker_timeout":
            await blocked.wait()
        return payload

    for name in (CHANNEL_PREPARE, CHANNEL_ACCEPTED):
        service.register_host_ingress(name, wait_for_release)
    host, remote = _QueueReader(), _QueueReader()
    server = asyncio.create_task(service.serve(remote, _QueueWriter(host)))
    client = IsolatedFeatureClient(host, _QueueWriter(remote))
    try:
        await client.initialize(config={})
        sender = ChannelSender(
            SubprocessIsolatedFeatureClient(command=(), client=client), url="https://invalid.invalid",
            token=SecretStr("unused"), receipt_key=str.encode, media_notice="", rpc_timeout=0.5,
        )
        assert await dispatch_next(box, sender, nullcontext)
        replica = channel()
        async with replica.next() as other:
            assert other.turn.event.peer == "two"
            assert await box.budget.snapshot(other.conn) == before
            assert await other.conn.fetchval(
                "UPDATE kestrel_private_inbox SET retry_at=clock_timestamp() "
                "WHERE state='ready' AND retry_at IS NOT NULL RETURNING TRUE"
            )
        async with replica.next() as saved:
            assert saved.state == "ready" and saved.reply("").text == "resposta"
            await saved.claim(Expense.DELIVERY)
        assert await dispatch_next(replica, sender, nullcontext)
        async with replica.next() as following:
            assert following.operation == b"b" * 32
            assert await following.conn.fetchval(
                "SELECT state FROM kestrel_private_inbox WHERE operation=$1", b"a" * 32
            ) == "unknown"
    finally:
        blocked.set()
        await client.shutdown()
        await client.close()
        await server


async def test_locked_session_page_cannot_starve_another_owner(channel):
    box = channel()
    async with box.pool.acquire() as conn:
        assert await conn.fetchval("SELECT to_regclass('kestrel_private_pending') IS NOT NULL")
        await conn.execute("INSERT INTO bindings VALUES ('three',$1,1)", uuid4())
        for key, peer in enumerate(("one", "two", "three")):
            assert await submit(box, bytes([key]), peer)
        await conn.execute(
            "SELECT pg_advisory_lock(hashtextextended(session::text,0)) FROM bindings WHERE peer!='three'"
        )
        try:
            async with channel().next() as work:
                assert work.turn.event.peer == "three"
        finally:
            await conn.execute("SELECT pg_advisory_unlock_all()")

@pytest.mark.parametrize("ledger", [100], indirect=True)
async def test_private_claim_supplies_only_its_own_authority(channel, tmp_path):
    from kestrel_sdk.spending import InferenceTariff
    from kestrel_sovereign.services.sponsor_dispatch import (
        DispatchDenied, SponsorPolicy, ToolAllowance, current_dispatch,
    )

    policy = SponsorPolicy(model="provider/model", provider_slug="provider", credential=os.urandom(32).hex(),
                           provider_context_tokens=2, tariff=InferenceTariff(2,1,1,1,0),
                           tools=(ToolAllowance(feature="Other", tool="expensive", micros=101),))
    box = channel(policy)
    assert await submit(box, b"s", "one")
    async with box.next() as work:
        await work.claim(Expense.MODEL)
        with await work.dispatch_scope():
            dispatch = current_dispatch()
            assert dispatch.authority.operation == work.operation
            from datetime import UTC, datetime, timedelta

            from kestrel_sovereign.features.security.approval_queue import ApprovalQueue, ApprovalRequest
            from kestrel_sovereign.services.channel_approval import ApprovalPolicy, approval_listener

            async def forbidden_offer(prompt):
                pytest.fail("unpriced tool must not trigger a billable approval")

            offer = ApprovalPolicy(lambda req: req.tool_name, "Once", "Deny", timedelta(seconds=2), 0.1)
            listener = approval_listener(ApprovalQueue(), work, forbidden_offer, offer)
            request = ApprovalRequest("test", "TaskFeature", "list_my_tasks", {}, datetime.now(UTC))
            assert not listener.offers(request)
            await listener.notify(request)
            from kestrel_sovereign.features.security.permissions import PermissionStore
            from kestrel_sovereign.services.channel_approval import ApprovalPrompt

            store = PermissionStore(str(tmp_path / "approval.db"))
            await store.initialize()
            assert await ApprovalQueue(permission_store=store).request_approval(
                request.feature_name, request.tool_name, {}, timeout=0.1
            ) == (False, "denied")
            audit, = await store.get_audit_log()
            assert audit["decision"] == "auto_denied" and audit["tool"] == request.tool_name
            priced = ApprovalRequest("too-much", "Other", "expensive", {}, datetime.now(UTC))
            prompt = ApprovalPrompt(work, offer, priced, priced.tool_name)
            before = await box.budget.snapshot(work.conn)
            with pytest.raises(TurnRefused, match="action not funded"):
                await prompt.claim(Expense.DELIVERY)
            assert await box.budget.snapshot(work.conn) == before
            from kestrel_sovereign.command_handler import CommandHandler

            handler = CommandHandler(None)
            for text in ("!backup", " !BaCkUp remote", "!promote-backup", "!feature-add example"):
                with pytest.raises(DispatchDenied, match="Command"):
                    await handler.handle(text)
            import asyncio
            # The second connection is occupied just like another live worker.
            async with box.pool.acquire() as occupied:
                async with asyncio.timeout(3):
                    await asyncio.gather(dispatch.authorize(40), dispatch.authorize(60))
                with pytest.raises(DispatchDenied):
                    await dispatch.authorize(1)
                async with occupied.transaction():
                    await box.forget(occupied, work.turn.route.session)
            assert await work.conn.fetchval("SELECT TRUE FROM bindings WHERE peer='one'")
            with pytest.raises(DispatchDenied):
                await dispatch.authorize(0)
        assert current_dispatch() is None
        await work.discard()


@pytest.mark.parametrize("ledger", [100], indirect=True)
async def test_private_billing_never_reaches_an_owner_only_callback(channel, tmp_path):
    from kestrel_sdk.spending import InferenceTariff
    from kestrel_sovereign.llm.invocation_context import LLMInvocationContext
    from kestrel_sovereign.llm.service import LLMService
    from kestrel_sovereign.services.sponsor_dispatch import SponsorPolicy

    box = channel(SponsorPolicy(model="provider/model", provider_slug="provider", credential=os.urandom(32).hex(),
        provider_context_tokens=2, tariff=InferenceTariff(2,1,1,1,0)))
    assert await submit(box, b"m", "one")
    llm = LLMService(agent_data_dir=tmp_path)
    try:
        async def charge(**usage):
            await box.pool.execute("INSERT INTO billing VALUES ('owner')")

        async def sponsored(*, sponsor_id, **usage):
            await box.pool.execute("INSERT INTO billing VALUES ($1)", sponsor_id)

        await box.pool.execute("CREATE TABLE billing (payer TEXT NOT NULL)")
        async with box.next() as work:
            await work.claim(Expense.MODEL)
            with await work.dispatch_scope():
                import httpx
                import openai
                from kestrel_sovereign.llm.retry import is_retryable_error
                from kestrel_sovereign.services.sponsor_dispatch import DispatchDenied

                rejected = DispatchDenied("Sponsor authorization unavailable")
                assert not is_retryable_error(rejected)
                request = httpx.Request("POST", "https://example.test")
                wrapped = openai.APIConnectionError(request=request)
                wrapped.__cause__ = rejected
                assert not is_retryable_error(wrapped)
                auth = openai.AuthenticationError("revoked", response=httpx.Response(401,request=request), body=None)
                llm._maybe_disable_route({"name":"openrouter"}, auth)
                assert "openrouter" not in llm._disabled_routes
                from kestrel_sovereign.llm.openrouter_adapter import OpenRouterAdapter
                llm._disabled_routes["openrouter:api"] = "owner auth failed"
                route = {"name":"openrouter:api", "adapter":OpenRouterAdapter()}
                assert llm._available_providers([{"name":"different:api"}, route]) == [route]
                for callback in (charge, sponsored):
                    llm.set_metering_callback(callback)
                    await llm._log_llm_call(
                        provider="openrouter", model=box.sponsor_policy.model,
                        duration_ms=1, success=True, input_tokens=1, output_tokens=1,
                        invocation_context=LLMInvocationContext(companion_id="one", user_id="one"),
                    )
            assert [r["payer"] for r in await work.conn.fetch("SELECT * FROM billing")] == [box.window.sponsor]
            await work.discard()
    finally:
        await llm.close()

@pytest.mark.parametrize("ledger", [100], indirect=True)
async def test_missing_policy_refuses_before_claim_or_overhead(channel):
    box = channel()
    assert await submit(box,b"z","one")
    async with box.next() as work:
        with pytest.raises(TurnRefused, match="provider limit"):
            await work.claim(Expense.MODEL)
        assert not await work.conn.fetchval("SELECT count(*) FROM kestrel_sponsor_expenses WHERE claimed_at IS NOT NULL")
        await work.discard()


@pytest.mark.parametrize("finish", ["generated", "discard"])
async def test_sponsor_finalization_drains_borrowed_channel_connection(channel, finish):
    import asyncio

    box = channel()
    assert await submit(box, b"d", "one")
    async with box.next() as work:
        await work.claim(Expense.MODEL)
        async with work.dispatch_connection() as conn:
            task = asyncio.create_task(work.generated("Oi") if finish == "generated" else work.discard())
            await conn.execute("SELECT 1")
            assert not task.done()
        await task
        with pytest.raises(TurnRefused, match="finished"):
            async with work.dispatch_connection():
                pytest.fail("worker must have stopped lending the connection")
