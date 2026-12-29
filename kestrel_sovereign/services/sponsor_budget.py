"""Single-window, sponsor-only authorizations on a host's PostgreSQL connection.

All mutations require the caller's transaction. Commit the claim before the
external effect. An ambiguous outcome remains claimed, including after restart.
"""

from dataclasses import dataclass, replace
from datetime import datetime

import asyncpg
from kestrel_sdk.spending import (
    BudgetSnapshot,
    CostCeiling,
    Expense,
    SpendingWindow,
    validate_micros,
)


class BudgetConflict(ValueError):
    """The budget, reservation or evidence does not match its original authority."""


@dataclass(frozen=True, slots=True)
class SponsorSnapshot(BudgetSnapshot):
    """Provider commitments are a breakdown of the fixed hold, never additive."""

    provider: BudgetSnapshot | None


class SponsorBudget:
    # A receipt may reach a host before its first schema upgrade. A zero
    # dispatched amount alone does not distinguish a free send from an
    # older full-price claim. Only an explicit delivery deadline binds it.
    _CLAIM_LIMITS = """
        ceiling, (to_jsonb(e)->>'dispatched')::bigint AS dispatched,
        (to_jsonb(e)->>'dispatch_until') IS NOT NULL AS has_deadline
    """

    def __init__(self, campaign: str, *, delivery_rate_micros: int | None = None):
        if not campaign.strip():
            raise ValueError("Missing campaign")
        self.campaign = campaign
        # Only a reviewed, fixed tariff can settle below the positive hold.
        # Missing evidence keeps the original full-ceiling behavior.
        self.delivery_rate_micros = (
            None if delivery_rate_micros is None else validate_micros(delivery_rate_micros)
        )

    @staticmethod
    async def install(conn: asyncpg.Connection) -> None:
        """Run once at provisioning in the embedding host's database."""
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS kestrel_sponsor_budgets (
                campaign TEXT PRIMARY KEY,
                sponsor TEXT NOT NULL,
                starts_at TIMESTAMPTZ NOT NULL,
                ends_at TIMESTAMPTZ NOT NULL,
                limit_micros BIGINT NOT NULL CHECK (limit_micros > 0),
                fixed_hold_micros BIGINT NOT NULL CHECK (fixed_hold_micros >= 0),
                held BIGINT NOT NULL DEFAULT 0 CHECK (held >= 0),
                committed BIGINT NOT NULL DEFAULT 0 CHECK (committed >= 0),
                paused BOOLEAN NOT NULL DEFAULT FALSE,
                CHECK (starts_at < ends_at),
                CHECK (held >= fixed_hold_micros),
                CHECK (held <= limit_micros - committed)
            );
            CREATE TABLE IF NOT EXISTS kestrel_sponsor_expenses (
                campaign TEXT NOT NULL REFERENCES kestrel_sponsor_budgets(campaign),
                operation BYTEA NOT NULL,
                binding BYTEA NOT NULL,
                component TEXT NOT NULL,
                ceiling BIGINT NOT NULL CHECK (ceiling > 0),
                claimed_at TIMESTAMPTZ,
                receipt BYTEA,
                actual BIGINT CHECK (actual BETWEEN 0 AND ceiling),
                PRIMARY KEY (campaign, operation, component),
                UNIQUE (campaign, receipt),
                CHECK (receipt IS NULL OR claimed_at IS NOT NULL)
            );
            ALTER TABLE kestrel_sponsor_budgets ADD COLUMN IF NOT EXISTS
                provider_limit BIGINT CHECK (provider_limit BETWEEN 0 AND fixed_hold_micros);
            ALTER TABLE kestrel_sponsor_expenses ADD COLUMN IF NOT EXISTS
                dispatched BIGINT NOT NULL DEFAULT 0 CHECK (dispatched BETWEEN 0 AND ceiling),
                ADD COLUMN IF NOT EXISTS dispatch_until TIMESTAMPTZ;
        """)

    @staticmethod
    def _transaction(conn: asyncpg.Connection):
        if not conn.is_in_transaction():
            raise RuntimeError("Sponsor operations require an active transaction")

    async def activate(
        self,
        conn: asyncpg.Connection,
        window: SpendingWindow,
        *,
        provider_limit: int | None = None,
        receipts_only: bool = False,
    ) -> BudgetSnapshot:
        """A retry cannot renew, expand or transfer a campaign."""
        self._transaction(conn)
        if receipts_only:
            if provider_limit is not None:
                raise BudgetConflict("A receipts-only host cannot approve a provider")
            if not await conn.fetchval(
                "SELECT to_regclass('kestrel_sponsor_budgets') IS NOT NULL"
            ):
                raise BudgetConflict("No spending window has been authorized")
            view = await self.snapshot(conn)
            if view.window != window:
                raise BudgetConflict("Receipts belong to another spending window")
            return view
        # Old embedding hosts ran install once. Upgrade those ledgers before
        # enabling paid dispatch. A receipt processor never needs DDL.
        if not await conn.fetchval("""
            SELECT count(*)=3 FROM pg_attribute
             WHERE (attrelid,attname) IN (
                 (to_regclass('kestrel_sponsor_budgets'), 'provider_limit'),
                 (to_regclass('kestrel_sponsor_expenses'), 'dispatched'),
                 (to_regclass('kestrel_sponsor_expenses'), 'dispatch_until')
             ) AND NOT attisdropped
        """):
            await self.install(conn)
        if provider_limit is not None and not (
            0 < validate_micros(provider_limit) <= window.fixed_hold_micros
        ):
            raise BudgetConflict("Provider liability exceeds the fixed hold")
        await conn.execute(
            """
            INSERT INTO kestrel_sponsor_budgets
                (campaign,sponsor,starts_at,ends_at,limit_micros,fixed_hold_micros,held,provider_limit)
            VALUES ($1,$2,$3,$4,$5,$6,$6,$7) ON CONFLICT (campaign) DO NOTHING
        """,
            self.campaign,
            window.sponsor,
            window.starts_at,
            window.ends_at,
            window.limit_micros,
            window.fixed_hold_micros,
            provider_limit,
        )
        view = await self.snapshot(conn)
        persisted = await self.provider_limit(conn)
        if view.window != window or provider_limit != persisted:
            raise BudgetConflict("A different window already owns this campaign")
        return view

    async def provider_limit(self, conn: asyncpg.Connection) -> int | None:
        # Previous ledgers support settlement and audit without a DDL
        # privilege. Only activation can create a paid dispatch allowance.
        return await conn.fetchval(
            """SELECT (to_jsonb(b)->>'provider_limit')::bigint
                 FROM kestrel_sponsor_budgets b WHERE campaign=$1""",
            self.campaign,
        )

    async def snapshot(self, conn: asyncpg.Connection) -> SponsorSnapshot:
        row = await conn.fetchrow(
            """SELECT sponsor,starts_at,ends_at,limit_micros,fixed_hold_micros,committed,held,paused,
                      (to_jsonb(b)->>'provider_limit')::bigint AS provider_limit,
                      usage.settled,usage.pending
                 FROM kestrel_sponsor_budgets b
                 LEFT JOIN LATERAL (
                    SELECT COALESCE(SUM(actual),0)::bigint AS settled,
                           COALESCE(SUM((to_jsonb(e)->>'dispatched')::bigint)
                                    FILTER (WHERE actual IS NULL),0)::bigint AS pending
                      FROM kestrel_sponsor_expenses e
                     WHERE e.campaign=b.campaign AND component=$2
                       AND to_jsonb(b)->>'provider_limit' IS NOT NULL
                 ) usage ON TRUE
                WHERE b.campaign=$1""",
            self.campaign,
            Expense.MODEL.value,
        )
        if row is None:
            raise BudgetConflict("No spending window has been authorized")
        window = SpendingWindow(
            row["sponsor"],
            row["starts_at"],
            row["ends_at"],
            row["limit_micros"],
            row["fixed_hold_micros"],
        )
        provider = None
        if row["provider_limit"] is not None:
            provider = BudgetSnapshot(
                replace(
                    window, limit_micros=row["provider_limit"], fixed_hold_micros=0
                ),
                row["settled"],
                row["pending"],
                row["paused"],
            )
        return SponsorSnapshot(
            window, row["committed"], row["held"], row["paused"], provider
        )

    async def pause(self, conn: asyncpg.Connection) -> None:
        self._transaction(conn)
        await conn.execute(
            "UPDATE kestrel_sponsor_budgets SET paused=TRUE WHERE campaign=$1",
            self.campaign,
        )
        await self._release_unused(conn, None)

    async def cancel_binding(self, conn: asyncpg.Connection, binding: bytes) -> None:
        """Release unused work on withdrawal. Any claim with an unknown outcome survives."""
        if not binding:
            raise ValueError("Require a route key")
        await self.lock(conn)
        await self._release_unused(conn, binding)

    async def cancel_operation(
        self, conn: asyncpg.Connection, operation: bytes
    ) -> None:
        """Discard one stale turn without releasing a claimed or ambiguous effect."""
        if not operation:
            raise ValueError("Require an operation key")
        await self.lock(conn)
        await self._release_unused(conn, None, operation)

    async def _release_unused(
        self,
        conn: asyncpg.Connection,
        binding: bytes | None,
        operation: bytes | None = None,
    ) -> None:
        await conn.execute(
            """
            WITH unused AS (
                UPDATE kestrel_sponsor_expenses SET actual=0
                 WHERE campaign=$1 AND claimed_at IS NULL AND actual IS NULL
                   AND ($2::bytea IS NULL OR binding=$2) AND ($3::bytea IS NULL OR operation=$3)
                RETURNING ceiling,component
            )
            UPDATE kestrel_sponsor_budgets b SET held=held-(
                SELECT COALESCE(sum(ceiling),0) FROM unused
                 WHERE component<>$4 OR to_jsonb(b)->>'provider_limit' IS NULL
            ) WHERE campaign=$1
            """,
            self.campaign,
            binding,
            operation,
            Expense.MODEL.value,
        )

    async def lock(self, conn: asyncpg.Connection) -> None:
        self._transaction(conn)
        if not await conn.fetchval(
            "SELECT TRUE FROM kestrel_sponsor_budgets WHERE campaign=$1 FOR UPDATE",
            self.campaign,
        ):
            raise BudgetConflict("No spending window has been authorized")

    async def reserve(
        self,
        conn: asyncpg.Connection,
        window: SpendingWindow,
        operation: bytes,
        binding: bytes,
        quote: CostCeiling,
    ) -> bool:
        """Only a first, funded reservation can return true, even across replicas."""
        if not operation or not binding:
            raise ValueError("Require stable operation and route keys")
        await self.lock(conn)
        view = await self.snapshot(conn)
        if view.window != window:
            raise BudgetConflict("Sponsor authority changed")
        if await conn.fetchval(
            """
            SELECT TRUE FROM kestrel_sponsor_expenses WHERE campaign=$1 AND operation=$2
        """,
            self.campaign,
            operation,
        ):
            return False
        now = await conn.fetchval("SELECT clock_timestamp()")
        # The complete provider pool is already held. Each operation gets a
        # ceiling inside it. Only the serialized dispatch consumes that pool.
        amount = quote.total
        if view.provider is not None:
            if not view.provider.permits(now, quote.model):
                return False
            amount -= quote.model
        if not view.permits(now, amount):
            return False
        await conn.execute(
            """
            UPDATE kestrel_sponsor_budgets SET held=held+$2 WHERE campaign=$1
        """,
            self.campaign,
            amount,
        )
        await conn.executemany(
            """
            INSERT INTO kestrel_sponsor_expenses (campaign,operation,binding,component,ceiling)
            VALUES ($1,$2,$3,$4,$5)
        """,
            [
                (self.campaign, operation, binding, item.value, quote.amount(item))
                for item in Expense
                if quote.amount(item)
            ],
        )
        return True

    async def claim(
        self,
        conn: asyncpg.Connection,
        window: SpendingWindow,
        operation: bytes,
        binding: bytes,
        item: Expense,
        required: int,
        *,
        expires_at: datetime,
    ) -> bool:
        """Recheck a fresh upper bound and the route's deadline immediately before each effect."""
        if not validate_micros(required):
            raise ValueError("Positive upper bound required")
        rate = self.delivery_rate_micros if item is Expense.DELIVERY else None
        if rate is not None and rate > required:
            return False
        await self.lock(conn)
        view = await self.snapshot(conn)
        now = await conn.fetchval("SELECT clock_timestamp()")
        if view.window != window or not view.permits(now, 0) or now >= expires_at:
            return False
        claimed = bool(
            await conn.fetchval(
                """
            UPDATE kestrel_sponsor_expenses SET claimed_at=clock_timestamp()
             WHERE campaign=$1 AND operation=$2 AND binding=$3 AND component=$4 AND ceiling >= $5
               AND claimed_at IS NULL AND actual IS NULL
            RETURNING TRUE
        """,
                self.campaign,
                operation,
                binding,
                item.value,
                required,
            )
        )

        if claimed and (
            rate is not None
            or (item is Expense.MODEL and await self.provider_limit(conn) is not None)
        ):
            # A delivery is a single dispatch. Bind its reviewed amount and
            # deadline inside this claim, before any send or later restart.
            await conn.execute(
                """UPDATE kestrel_sponsor_expenses
                      SET dispatch_until=$4, dispatched=COALESCE($5, dispatched)
                     WHERE campaign=$1 AND operation=$2 AND component=$3""",
                self.campaign,
                operation,
                item.value,
                min(expires_at, window.ends_at),
                rate,
            )
        return claimed

    async def authorize_dispatch(
        self,
        conn: asyncpg.Connection,
        window: SpendingWindow,
        operation: bytes,
        binding: bytes,
        required: int,
        *,
        expires_at: datetime,
    ) -> datetime | None:
        """Consume part of a claimed model/tool hold before one irreversible attempt.

        A retry is another attempt. Timeouts and cancellations never refund it.
        This partitions a hold, so it does not count against the campaign twice.
        Return the earliest permitted deadline for a final pre-send check.
        Resolve the active binding and commit in this transaction before sending.
        """
        if not await self.can_dispatch(
            conn,
            window,
            operation,
            binding,
            required,
            expires_at=expires_at,
        ):
            return None
        return await conn.fetchval(
            """UPDATE kestrel_sponsor_expenses SET dispatched=dispatched+$4
                 WHERE campaign=$1 AND operation=$2 AND component=$3
                   AND clock_timestamp() < LEAST(dispatch_until, $5::timestamptz)
                RETURNING LEAST(dispatch_until, $5::timestamptz)""",
            self.campaign,
            operation,
            Expense.MODEL.value,
            required,
            min(expires_at, window.ends_at),
        )

    async def can_dispatch(
        self,
        conn: asyncpg.Connection,
        window: SpendingWindow,
        operation: bytes,
        binding: bytes,
        required: int,
        *,
        expires_at: datetime,
    ) -> bool:
        """Check under the campaign lock. Only authorize_dispatch consumes the allowance."""
        amount = validate_micros(required)
        # The aggregate below needs a fresh snapshot *after* the campaign
        # lock. A repeatable snapshot can miss another participant's debit.
        if await conn.fetchval("SHOW transaction_isolation") != "read committed":
            raise BudgetConflict("Sponsor dispatch requires READ COMMITTED")
        await self.lock(conn)
        view = await self.snapshot(conn)
        if (
            view.window != window
            or view.provider is None
            or not view.provider.permits(
                await conn.fetchval("SELECT clock_timestamp()"), amount
            )
        ):
            return False
        return bool(
            await conn.fetchval(
                """
            SELECT TRUE FROM kestrel_sponsor_expenses
             WHERE campaign=$1 AND operation=$2 AND binding=$3 AND component=$4
               AND claimed_at IS NOT NULL AND actual IS NULL
               AND dispatched <= ceiling-$5
               AND clock_timestamp() >= $6 AND clock_timestamp() < $7
               AND clock_timestamp() < dispatch_until
             FOR UPDATE
            """,
                self.campaign,
                operation,
                binding,
                Expense.MODEL.value,
                amount,
                window.starts_at,
                min(expires_at, window.ends_at),
            )
        )

    async def record_pending(
        self, conn: asyncpg.Connection, operation: bytes, item: Expense, receipt: bytes
    ) -> None:
        """Record provider acceptance. This deliberately leaves the full amount on hold."""
        await self.lock(conn)
        if not receipt or not await conn.fetchval(
            """
            UPDATE kestrel_sponsor_expenses SET receipt=$4
             WHERE campaign=$1 AND operation=$2 AND component=$3 AND claimed_at IS NOT NULL
               AND (receipt=$4 OR (receipt IS NULL AND actual IS NULL))
            RETURNING TRUE
        """,
            self.campaign,
            operation,
            item.value,
            receipt,
        ):
            raise BudgetConflict("Provider reference conflicts with the claim")

    @staticmethod
    def _authorized_maximum(row, item: Expense, provider_limit: int | None) -> int:
        if item is Expense.DELIVERY and row["has_deadline"]:
            if row["dispatched"] is None or not 0 <= row["dispatched"] <= row["ceiling"]:
                raise BudgetConflict("Invalid delivery authorization")
            return row["dispatched"]
        if item is Expense.MODEL and provider_limit is not None:
            return min(provider_limit, row["dispatched"])
        return row["ceiling"]

    async def reconcile(
        self, conn: asyncpg.Connection, operation: bytes, item: Expense, actual: int
    ) -> bool:
        """Settle a known result once. Zero releases unclaimed work or a confirmed no-charge result."""
        validate_micros(actual)
        await self.lock(conn)
        row = await conn.fetchrow(
            f"""
            SELECT actual,claimed_at,{self._CLAIM_LIMITS}
              FROM kestrel_sponsor_expenses e
             WHERE campaign=$1 AND operation=$2 AND component=$3 FOR UPDATE
        """,
            self.campaign,
            operation,
            item.value,
        )
        if row is None or (actual and not row["claimed_at"]):
            raise BudgetConflict("No matching authorized expense")
        if row["actual"] is not None:
            if row["actual"] != actual:
                raise BudgetConflict("Conflicting settlement")
            return False
        provider_limit = (
            await self.provider_limit(conn) if item is Expense.MODEL else None
        )
        if actual > self._authorized_maximum(row, item, provider_limit):
            raise BudgetConflict("Expense exceeds its authorized upper bound")
        await conn.execute(
            """
            UPDATE kestrel_sponsor_expenses SET actual=$4
             WHERE campaign=$1 AND operation=$2 AND component=$3
        """,
            self.campaign,
            operation,
            item.value,
            actual,
        )
        if provider_limit is not None:
            # Above, the provider breakdown moved from pending to settled.
            # Its enclosing fixed hold remains reserved for the whole window.
            return True
        await conn.execute(
            """
            UPDATE kestrel_sponsor_budgets SET held=held-$2,committed=committed+$3 WHERE campaign=$1
        """,
            self.campaign,
            row["ceiling"],
            actual,
        )
        return True

    async def confirm_delivery(self, conn: asyncpg.Connection, receipt: bytes) -> bool:
        """Settle a matched receipt at the rate authorized by the sending host."""
        self._transaction(conn)
        row = await conn.fetchrow(
            f"""
            SELECT operation,{self._CLAIM_LIMITS}
              FROM kestrel_sponsor_expenses e
             WHERE campaign=$1 AND receipt=$2 AND component=$3
        """,
            self.campaign,
            receipt,
            Expense.DELIVERY.value,
        )
        if row is None:
            return False
        charge = self._authorized_maximum(row, Expense.DELIVERY, None)
        return await self.reconcile(conn, row["operation"], Expense.DELIVERY, charge)

    async def audit_statement(
        self,
        conn: asyncpg.Connection,
        *,
        fixed_micros: int,
        charges: dict[tuple[bytes, Expense], int],
    ) -> bool:
        """Compare one complete, cumulative statement without releasing any uncertain spend.

        Each entry totals all calls for one operation and component. A discrepancy pauses
        dispatch in this transaction. The caller must commit even on a negative result.
        """
        validate_micros(fixed_micros)
        for (operation, part), amount in charges.items():
            if (
                not isinstance(operation, bytes)
                or not operation
                or not isinstance(part, Expense)
            ):
                raise ValueError("Expected operation and component")
            validate_micros(amount)
        await self.lock(conn)
        view = await self.snapshot(conn)
        rows = await conn.fetch(
            f"""
            SELECT operation,component,actual,claimed_at,{self._CLAIM_LIMITS}
              FROM kestrel_sponsor_expenses e WHERE campaign=$1
        """,
            self.campaign,
        )
        provider_limit = await self.provider_limit(conn)
        covered = {}
        held = view.window.fixed_hold_micros
        committed = 0
        for row in rows:
            settled = row["actual"]
            item = Expense(row["component"])
            if item is not Expense.MODEL or provider_limit is None:
                if settled is None:
                    held += row["ceiling"]
                else:
                    committed += settled
            if row["claimed_at"] is not None:
                covered[(row["operation"], item)] = (
                    settled,
                    self._authorized_maximum(row, item, provider_limit),
                )
        verified = (
            held == view.held
            and committed == view.committed
            and fixed_micros <= view.window.fixed_hold_micros - (provider_limit or 0)
            and covered.keys() == charges.keys()
            and (
                provider_limit is None
                or sum(
                    amount
                    for (_, part), amount in charges.items()
                    if part is Expense.MODEL
                )
                <= provider_limit
            )
            and all(
                charges[key] <= ceiling if actual is None else charges[key] == actual
                for key, (actual, ceiling) in covered.items()
            )
        )
        if not verified:
            await self.pause(conn)
        return verified
