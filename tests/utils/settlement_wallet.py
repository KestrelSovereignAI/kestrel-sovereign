"""Fake wallets for the declared delegated settlement contract (#4328).

``SettlementWallet`` declares ``DelegatedSettlementCapability`` with the exact
status shape and keeps the creditor wallet's own guarantee the way a real
wallet must: one durable hold per allocation, and a release that credits and
marks the allocation released together, idempotently per
``(allocation_id, agent_id)``. A second release of a released allocation
pays nothing. Its knobs let a test make the release or status read lie,
raise or disagree.

These are fakes only. A test against a real wallet that declares the
capability is owed by #4328 PR-B or KestrelSovereignAI/kestrel-feature-wallet#16.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Optional

from kestrel_sovereign.spawn.delegated_wallet import (
    DELEGATED_ALLOCATION_STATUS_FIELDS,
    DELEGATED_ALLOCATION_STATUS_KEY,
    DelegatedAllocationStatus,
    DelegatedSettlementCapability,
)

SETTLEMENT_CAPABILITY = DelegatedSettlementCapability(
    status_key=DELEGATED_ALLOCATION_STATUS_KEY,
    status_fields=DELEGATED_ALLOCATION_STATUS_FIELDS,
)


def _require_positive_release(amount) -> None:
    """Refuse a release that is not a positive amount, as the real wallet does.

    kestrel-feature-wallet main (3b86ebc) normalizes every delegated release
    through ``_debit_intent_amount``, which raises ``ValueError`` for a
    non-finite amount or one at or below zero, before reading the allocation.
    """
    normalized = Decimal(amount)
    if not normalized.is_finite() or normalized <= 0:
        raise ValueError("durable debit intent amount must be positive")


class PlainWallet:
    """A wallet with balances, durable debit intents and plain deposits."""

    def __init__(self, agent_id=None, initial_balance=Decimal("0"), initial_currency="FIL"):
        self.agent_id = agent_id
        self._currency = initial_currency
        self._balances = {initial_currency: {"main": Decimal(initial_balance)}}
        self.deposits: list[tuple[Decimal, str]] = []
        self._debit_intents: dict[str, dict] = {}

    async def initialize(self):
        return None

    def _bal(self, currency, balance_type="main"):
        return self._balances.get(currency, {}).get(balance_type, Decimal("0"))

    def can_afford(self, amount, currency=None):
        return self._bal(currency or self._currency) >= amount

    def get_balance(self, currency=None, balance_type="main"):
        return self._bal(currency or self._currency, balance_type)

    async def transfer(self, amount, memo="", currency=None):
        currency = currency or self._currency
        if self._bal(currency) < amount:
            return False
        self._balances[currency]["main"] = self._bal(currency) - amount
        return True

    async def prepare_debit_intent(self, *, idempotency_key, amount, memo, currency):
        self._debit_intents.setdefault(
            idempotency_key,
            {"amount": amount, "memo": memo, "currency": currency, "outcome": False},
        )
        return idempotency_key

    async def execute_debit_intent(self, intent_id):
        intent = self._debit_intents[intent_id]
        if intent["outcome"] is True:
            return True
        outcome = await self.transfer(intent["amount"], intent["memo"], intent["currency"])
        intent["outcome"] = outcome
        return outcome

    async def resolve_debit_intent(self, intent_id):
        return self._debit_intents[intent_id]["outcome"]

    async def deposit(self, amount, currency=None, to_audit=False, memo=""):
        currency = currency or self._currency
        self._balances.setdefault(currency, {}).setdefault("main", Decimal("0"))
        self._balances[currency]["main"] += amount
        self.deposits.append((amount, memo))
        return True


class UndeclaredDurableWallet(PlainWallet):
    """Durable hold and release methods, with no declared capability.

    Its release credits every time it is called: methods alone are not the
    exactly-once guarantee, which is why it is refused.
    """

    async def reserve_delegated_allocation(
        self, *, allocation_id, child_did, amount, memo, currency
    ):
        self._balances[currency]["main"] -= amount
        return True

    async def release_delegated_allocation(self, *, allocation_id, amount, currency):
        self._balances[currency]["main"] += amount
        return True


class SettlementWallet(PlainWallet):
    """A wallet declaring the settlement capability, idempotent per allocation."""

    kestrel_delegated_settlement_capability = SETTLEMENT_CAPABILITY

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        #: allocation_id -> {"amount", "currency", "released", "released_amount"}
        self.allocations: dict[str, dict[str, Any]] = {}
        self.release_calls: list[tuple[str, Decimal]] = []
        self.status_calls: list[tuple[str, str]] = []
        self.credits: list[Decimal] = []
        #: Raise this from the release, after crediting when ``pay_then_raise``.
        self.release_error: Optional[BaseException] = None
        self.pay_then_raise = False
        #: Report this instead of the true status.
        self.status_override: Optional[Any] = None
        self.status_error: Optional[BaseException] = None
        #: Report every allocation as provisioning a durable child.
        self.durable_child = False
        #: Credit a different amount than asked (a wallet that disagrees).
        self.credit_amount: Optional[Decimal] = None

    def seed_allocation(self, allocation_id: str, amount: Decimal, currency: str = "FIL") -> None:
        """Record an allocation already reserved (for a hand-built hold)."""
        self.allocations[allocation_id] = {
            "amount": Decimal(amount),
            "currency": currency,
            "released": False,
            "released_amount": Decimal("0"),
        }

    async def reserve_delegated_allocation(
        self, *, allocation_id, child_did, amount, memo, currency
    ):
        if allocation_id in self.allocations:
            return True
        if self._bal(currency) < amount:
            return False
        self._balances[currency]["main"] -= amount
        self.allocations[allocation_id] = {
            "amount": Decimal(amount),
            "currency": str(getattr(currency, "value", currency)),
            "released": False,
            "released_amount": Decimal("0"),
        }
        return True

    async def release_delegated_allocation(self, *, allocation_id, amount, currency):
        self.release_calls.append((allocation_id, Decimal(amount)))
        _require_positive_release(amount)
        record = self.allocations[allocation_id]
        if self.release_error is not None and not self.pay_then_raise:
            raise self.release_error
        if not record["released"]:
            # One transaction: credit and mark released, keyed by allocation.
            credited = Decimal(amount) if self.credit_amount is None else self.credit_amount
            self._balances[record["currency"]]["main"] += credited
            self.credits.append(credited)
            record["released"] = True
            record["released_amount"] = credited
        if self.release_error is not None:
            raise self.release_error
        return True

    async def delegated_allocation_status(self, *, allocation_id, agent_id):
        self.status_calls.append((allocation_id, agent_id))
        if self.status_error is not None:
            raise self.status_error
        if self.status_override is not None:
            return self.status_override
        record = self.allocations.get(allocation_id)
        if record is None:
            return None
        return DelegatedAllocationStatus(
            allocation_id=allocation_id,
            agent_id=agent_id,
            released=record["released"],
            amount=record["released_amount"],
            currency=record["currency"],
            durable_child=self.durable_child,
        )


class FencingSettlementWallet(SettlementWallet):
    """Declares that its capability covers the child-fencing release."""

    kestrel_delegated_settlement_capability = DelegatedSettlementCapability(
        status_key=DELEGATED_ALLOCATION_STATUS_KEY,
        status_fields=DELEGATED_ALLOCATION_STATUS_FIELDS,
        child_fencing_release=True,
    )

    async def release_and_fence_delegated_child_wallet(self, *, allocation_id, currency):
        raise AssertionError("PR-A never settles through the fencing release")


class DepositLedgerSettlement:
    """Mixin: a ledger whose ``deposit`` is its credit, declaring settlement.

    ``release_delegated_allocation`` makes the allocation's one credit through
    ``deposit`` and marks it released when that returns True. The status read
    reports ``settlement_released``; a ledger whose credit is a native write
    overrides it to read that write back, as a real wallet's status does.
    """

    kestrel_delegated_settlement_capability = SETTLEMENT_CAPABILITY

    def _released_allocations(self) -> dict:
        return vars(self).setdefault("_settled_allocations", {})

    async def release_delegated_allocation(self, *, allocation_id, amount, currency):
        _require_positive_release(amount)
        if await self.settlement_released(allocation_id) is not None:
            return True
        credited = await self.deposit(
            amount, currency, to_audit=False, memo=f"delegated release {allocation_id}",
        )
        if credited is not True:
            return False
        self._released_allocations()[allocation_id] = (
            Decimal(amount), str(getattr(currency, "value", currency)),
        )
        return True

    async def settlement_released(self, allocation_id) -> Optional[tuple[Decimal, str]]:
        return self._released_allocations().get(allocation_id)

    async def delegated_allocation_status(self, *, allocation_id, agent_id):
        released = await self.settlement_released(allocation_id)
        return DelegatedAllocationStatus(
            allocation_id=allocation_id,
            agent_id=agent_id,
            released=released is not None,
            amount=released[0] if released is not None else Decimal("0"),
            currency=released[1] if released is not None else "FIL",
            durable_child=False,
        )


def treat_creditor_as_live(monkeypatch) -> None:
    """Skip the live-creditor check for a test about refund custody alone.

    The check is covered in ``tests/unit/test_delegated_settlement.py``; a
    native custody test has no published creditor agent to keep live.
    """
    from kestrel_sovereign.multi_agent.agent_manager import AgentManager

    monkeypatch.setattr(
        AgentManager, "_creditor_wallet_is_live", lambda _self, _did, _wallet: True,
    )
