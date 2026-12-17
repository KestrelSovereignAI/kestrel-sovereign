import asyncio
import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import asyncpg
import pytest
from kestrel_sdk.spending import CostCeiling, Expense, SpendingWindow

from kestrel_sovereign.services.sponsor_budget import BudgetConflict, SponsorBudget
from tests.integration import test_execution_authority_postgres

native_pg = test_execution_authority_postgres.native_pg

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture
async def ledger(native_pg):
    _, _, schema = native_pg
    start = datetime.now(UTC) - timedelta(days=1)
    budget = SponsorBudget("campaign")
    window = SpendingWindow("sponsor", start, start + timedelta(days=30), 120_000_000)
    async with asyncpg.create_pool(
        os.environ["TEST_POSTGRES_URL"], min_size=2, max_size=2, server_settings={"search_path": schema}
    ) as pool:
        async with pool.acquire() as conn, conn.transaction():
            await budget.install(conn)
            await budget.activate(conn, window)
        yield pool, budget, window


async def test_two_hosts_race_for_last_funds_and_replay(ledger):
    pool, budget, window = ledger
    quote = CostCeiling(60_000_000, 59_000_000, 1_000_000)

    async def reserve(key):
        async with pool.acquire() as conn, conn.transaction():
            return await SponsorBudget("campaign").reserve(conn, window, key, b"user", quote)

    a, b = await asyncio.gather(reserve(b"a"), reserve(b"b"))
    assert a != b
    key = b"a" if a else b"b"
    assert not await reserve(key)
    async with pool.acquire() as conn, conn.transaction():
        assert (await budget.snapshot(conn)).remaining == 0

        async def claim(binding, amount=1):
            return await budget.claim(
                conn, window, key, binding, Expense.DELIVERY, amount, expires_at=window.ends_at
            )

        assert not await claim(b"changed")
        assert not await claim(b"user", 59_000_001)
        assert await claim(b"user")
        assert not await claim(b"user")
        await budget.record_pending(conn, key, Expense.DELIVERY, b"wamid")
        assert (await budget.snapshot(conn)).held == 120_000_000
        await budget.pause(conn)
    async with pool.acquire() as conn, conn.transaction():
        other = SponsorBudget("campaign")
        assert not await other.claim(conn, window, key, b"user", Expense.MODEL, 5, expires_at=window.ends_at)
        assert not await other.confirm_delivery(conn, b"unknown")
        assert await other.confirm_delivery(conn, b"wamid")
        assert not await other.confirm_delivery(conn, b"wamid")
        await other.reconcile(conn, key, Expense.MODEL, 0)
        status = await other.snapshot(conn)
        assert (status.committed, status.held, status.remaining, status.paused) == (
            59_000_000,
            0,
            61_000_000,
            True,
        )
        assert not await other.reserve(conn, window, b"after", b"user", CostCeiling(1, 1, 1))
        with pytest.raises(BudgetConflict):
            await other.reconcile(conn, key, Expense.DELIVERY, 0)


async def test_partial_costs_restart_expiry_and_unknown_outcomes(ledger):
    pool, budget, window = ledger
    async with pool.acquire() as conn, conn.transaction():
        assert await budget.reserve(conn, window, b"id", b"u", CostCeiling(400, 500, 100))
        with pytest.raises(BudgetConflict):
            await budget.reconcile(conn, b"id", Expense.MODEL, 50)
        assert not await budget.claim(
            conn, window, b"id", b"u", Expense.MODEL, 400, expires_at=window.starts_at
        )
        assert await budget.claim(conn, window, b"id", b"u", Expense.MODEL, 400, expires_at=window.ends_at)
        assert await budget.reconcile(conn, b"id", Expense.MODEL, 151)
        assert await budget.claim(conn, window, b"id", b"u", Expense.DELIVERY, 500, expires_at=window.ends_at)
        with pytest.raises(BudgetConflict):
            await budget.reconcile(conn, b"id", Expense.DELIVERY, 501)
        with pytest.raises(BudgetConflict):
            await budget.activate(conn, replace(window, limit_micros=window.limit_micros + 1))
        with pytest.raises(BudgetConflict):
            await budget.reserve(
                conn, replace(window, sponsor="other"), b"attack", b"u", CostCeiling(1, 1, 0)
            )
    async with pool.acquire() as conn, conn.transaction():
        status = await budget.activate(conn, window)
        assert status.held == 600 and status.committed == 151
        assert not await budget.reserve(conn, window, b"id", b"u", CostCeiling(1, 2, 0))
        assert not await budget.claim(
            conn, window, b"id", b"u", Expense.DELIVERY, 500, expires_at=window.ends_at
        )
        assert await budget.reconcile(conn, b"id", Expense.DELIVERY, 0)
        assert (await budget.snapshot(conn)).held == 100


async def test_missing_window_expired_future_and_rollback(ledger):
    pool, budget, window = ledger
    async with pool.acquire() as conn:
        with pytest.raises(RuntimeError):
            await budget.activate(conn, window)
        async with conn.transaction():
            with pytest.raises(BudgetConflict):
                await SponsorBudget("missing").reserve(conn, window, b"id", b"u", CostCeiling(1, 1, 0))
            for delta in (timedelta(days=-31), timedelta(days=31)):
                other = SponsorBudget(str(delta))
                shifted = replace(window, starts_at=window.starts_at + delta, ends_at=window.ends_at + delta)
                await other.activate(conn, shifted)
                assert not await other.reserve(conn, shifted, b"id", b"u", CostCeiling(1, 1, 0))
        with pytest.raises(TimeoutError):
            async with conn.transaction():
                assert await budget.reserve(conn, window, b"id", b"u", CostCeiling(1, 1, 1))
                raise TimeoutError
        assert (await budget.snapshot(conn)).held == 0


async def test_fixed_exposure_and_withdrawal_protect_claimed_work(ledger):
    pool, _, window = ledger
    budget = SponsorBudget("shared")
    window = replace(window, fixed_hold_micros=20_000_000)
    async with pool.acquire() as conn, conn.transaction():
        assert (await budget.activate(conn, window)).remaining == 100_000_000
        with pytest.raises(BudgetConflict):
            await budget.activate(conn, replace(window, fixed_hold_micros=0))
        assert not await budget.reserve(conn, window, b"x", b"one", CostCeiling(100_000_000, 1, 0))
        assert await budget.reserve(conn, window, b"x", b"one", CostCeiling(40, 20, 10))
        assert await budget.reserve(conn, window, b"y", b"two", CostCeiling(50, 30, 0))
        assert await budget.claim(conn, window, b"x", b"one", Expense.MODEL, 40, expires_at=window.ends_at)
        await budget.cancel_binding(conn, b"one")
        await budget.cancel_binding(conn, b"one")
        assert (await budget.snapshot(conn)).held == 20_000_120
        assert not await budget.claim(
            conn, window, b"x", b"one", Expense.DELIVERY, 20, expires_at=window.ends_at
        )
        await budget.pause(conn)
        assert (await budget.snapshot(conn)).held == 20_000_040
        assert await budget.reconcile(conn, b"x", Expense.MODEL, 10)
        assert (await budget.snapshot(conn)).remaining == 99_999_990


@pytest.mark.parametrize("underreport", [True, False])
async def test_ten_people_fixed_hold_concurrent_statements_and_nonrenewal(ledger, underreport):
    pool, _, window = ledger
    # A 30-day window across two calendar months. The fixed amount is a test fixture.
    budget = SponsorBudget("ten-people")
    start = datetime.now(UTC) - timedelta(days=16)
    window = replace(
        window, starts_at=start, ends_at=start + timedelta(days=30), fixed_hold_micros=20_000_000
    )
    async with pool.acquire() as conn, conn.transaction():
        await budget.activate(conn, window)

    async def attempt(index):
        operation = index.to_bytes(4, "big")
        sponsor = SponsorBudget(budget.campaign)
        binding = bytes([index % 10])
        async with pool.acquire() as conn, conn.transaction():
            quote = CostCeiling(800_000, 150_000, 50_000)
            if not await sponsor.reserve(conn, window, operation, binding, quote):
                return {}
            result = {}
            for item in Expense:
                amount = quote.amount(item)
                assert await sponsor.claim(
                    conn, window, operation, binding, item, amount, expires_at=window.ends_at
                )
                if index != 0:
                    assert await sponsor.reconcile(conn, operation, item, amount)
                result[operation, item] = amount
            return result

    first = await attempt(0)
    attempts = [first, *await asyncio.gather(*(attempt(n) for n in range(1, 120)))]
    charges = {k: v for attempt in attempts for k, v in attempt.items()}
    assert len(charges) == 300
    async with pool.acquire() as conn, conn.transaction():
        view = await budget.snapshot(conn)
        assert (view.committed, view.held, view.remaining) == (99_000_000, 21_000_000, 0)
        assert not await budget.reserve(conn, window, b"extra", b"binding", CostCeiling(1, 0, 0))
        assert await budget.audit_statement(conn, fixed_micros=20_000_000, charges=charges)
        with pytest.raises(BudgetConflict):
            await budget.activate(conn, replace(window, ends_at=window.ends_at + timedelta(days=1)))
        unknown = next(iter(first))
        charges[unknown] -= 1
        assert await budget.audit_statement(conn, fixed_micros=20_000_000, charges=charges)
        if underreport:
            settled = next(key for key in charges if key not in first and key[1] == Expense.MODEL)
            charges[settled] -= 1
        else:
            charges[unknown] += 2
        assert not await budget.audit_statement(conn, fixed_micros=20_000_000, charges=charges)
    async with pool.acquire() as conn, conn.transaction():
        after = await SponsorBudget(budget.campaign).snapshot(conn)
        assert after.paused and after.held + after.committed == 120_000_000
        assert not await budget.audit_statement(conn, fixed_micros=20_000_001, charges={})
