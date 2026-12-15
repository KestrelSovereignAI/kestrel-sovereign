"""Fake wallets for the declared delegated settlement contract (#4328).

They model kestrel-feature-wallet#16 as ct-4328-3 Parts A-B state it, over
the release kestrel-feature-wallet main (3b86ebc) already has:

* Every wallet is one creditor: its ``agent_id`` (the creditor's DID) is
  required, and every allocation row it has is keyed ``(allocation_id,
  agent_id)`` with that ``agent_id``. A status read keyed to another agent
  finds no row and raises NotFound; the release and the spent-allocation
  close look rows up by their own ``agent_id`` only (Part A item 3 (i)).
* ``SettlementWallet`` declares ``DelegatedSettlementCapability`` with the
  exact status shape and its NotFound class (``FakeAllocationNotFound``, a
  ``ValueError`` subclass like ``DelegatedAllocationNotFound``), and keeps the
  creditor wallet's own guarantee the way a real wallet must: one durable
  hold per allocation, and a release that credits and marks the allocation
  released together, idempotently per ``(allocation_id, agent_id)``. Its
  release refuses, as the real one does with a ``ValueError``, a
  non-positive amount, an allocation this wallet does not own, a currency
  other than the allocation's, an amount above the held amount, and a
  repeated release of another amount. Its status read raises NotFound for an
  allocation it does not have and ``FakeLedgerInconsistent`` for an
  inconsistent ledger; ``durable_child`` is derived from a child row. It does
  NOT declare the spent-allocation close.
* ``ZeroCloseSettlementWallet`` also declares ``close_spent_allocation`` and
  implements ``close_spent_delegated_allocation`` per Part A item 3.
* ``DepositLedgerSettlement`` is the same contract over a ledger whose
  credit is its ``deposit`` (a native write in the integration tests).

Their knobs let a test make the release or status read lie, raise or
disagree. These are fakes only. A test against a real wallet that declares
the capability is owed by #4328 PR-B or KestrelSovereignAI/kestrel-feature-wallet#16.
"""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from enum import Enum
from typing import Any, Optional

from kestrel_sovereign.spawn.delegated_wallet import (
    DELEGATED_ALLOCATION_STATUS_FIELDS,
    DELEGATED_ALLOCATION_STATUS_KEY,
    DelegatedAllocationStatus,
    DelegatedSettlementCapability,
)


class FakeCurrency(Enum):
    """A wallet's own balance key that is not a ``str``.

    kestrel-feature-wallet keys its balances by ``Currency``, a plain
    ``Enum``; a wallet built with ``initial_currency=FakeCurrency.FIL`` keys
    them the same way. Like that wallet's release (main 3b86ebc,
    ``_debit_intent_currency``), the fake's release normalizes the currency
    it is given to its own key type, so the value ``"FIL"`` and the key
    ``FakeCurrency.FIL`` credit the same balance.
    """

    FIL = "FIL"


class FakeAllocationNotFound(ValueError):
    """The wallet has no such allocation (#16 Part A (i), a ValueError subclass)."""


class FakeCurrencyMismatch(ValueError):
    """The currency differs from the allocation's (#16 Part A (ii))."""


class FakeLedgerInconsistent(RuntimeError):
    """The allocation and its child row disagree (#16 Part A (iii), C4')."""


class FakeRequiresFencing(RuntimeError):
    """A held allocation with a durable child: only the fence releases it."""


SETTLEMENT_CAPABILITY = DelegatedSettlementCapability(
    status_key=DELEGATED_ALLOCATION_STATUS_KEY,
    status_fields=DELEGATED_ALLOCATION_STATUS_FIELDS,
    status_not_found_error=FakeAllocationNotFound,
)
ZERO_CLOSE_CAPABILITY = replace(SETTLEMENT_CAPABILITY, close_spent_allocation=True)


def _currency_value(currency) -> str:
    return str(getattr(currency, "value", currency))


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


def _require_creditor(wallet) -> None:
    if not isinstance(wallet.agent_id, str) or not wallet.agent_id:
        raise TypeError(
            f"{type(wallet).__name__} needs its creditor's DID as agent_id: "
            "#16 keys every allocation (allocation_id, agent_id)"
        )


class SettlementWallet(PlainWallet):
    """A wallet declaring the settlement capability, idempotent per allocation."""

    kestrel_delegated_settlement_capability = SETTLEMENT_CAPABILITY

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _require_creditor(self)
        #: allocation_id -> {"amount", "currency", "released", "released_amount"};
        #: every row is this wallet's own, keyed (allocation_id, self.agent_id).
        self.allocations: dict[str, dict[str, Any]] = {}
        self.release_calls: list[tuple[str, Decimal]] = []
        self.close_spent_calls: list[str] = []
        #: The currency each release or spent-allocation close was given.
        self.call_currencies: list[Any] = []
        self.status_calls: list[tuple[str, str]] = []
        self.credits: list[Decimal] = []
        #: Raise this from the release, after crediting when ``pay_then_raise``.
        self.release_error: Optional[BaseException] = None
        self.pay_then_raise = False
        #: What the release returns (core never routes on it).
        self.release_returns: Any = True
        #: Report this instead of the true status.
        self.status_override: Optional[Any] = None
        #: Raise this from every status read, or from the next reads in turn.
        self.status_error: Optional[BaseException] = None
        self.status_errors: list[Optional[BaseException]] = []
        #: Every allocation reports a durable child row.
        self.durable_child = False
        #: The child row disagrees with its allocation: the status read raises.
        self.ledger_inconsistent = False
        #: Credit a different amount than asked (a wallet that disagrees).
        self.credit_amount: Optional[Decimal] = None

    def seed_allocation(self, allocation_id: str, amount: Decimal, currency: str = "FIL") -> None:
        """Record an allocation this wallet already reserved (a hand-built hold)."""
        self.allocations[allocation_id] = {
            "amount": Decimal(amount),
            "currency": currency,
            "released": False,
            "released_amount": None,
        }

    def _allocation(self, allocation_id: str, agent_id: str) -> dict[str, Any]:
        """The row keyed ``(allocation_id, agent_id)``, or NotFound.

        Every row is this wallet's own, so a read keyed to another agent
        finds nothing, as the real lookup filtering on ``agent_id`` does.
        """
        record = self.allocations.get(allocation_id) if agent_id == self.agent_id else None
        if record is None:
            raise FakeAllocationNotFound(
                f"no delegated allocation {allocation_id} for {agent_id}"
            )
        return record

    def _has_child(self, allocation_id: str) -> bool:
        return self.durable_child

    def _own_currency_key(self, currency: Any) -> Any:
        """``currency`` as this wallet's own balance key.

        kestrel-feature-wallet main (3b86ebc) normalizes a delegated release's
        currency with ``Currency(getattr(currency, "value", currency))``
        before it indexes its balances; this is the same normalization onto
        the key type this wallet was built with.
        """
        return type(self._currency)(_currency_value(currency))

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
            "released_amount": None,
        }
        return True

    async def release_delegated_allocation(self, *, allocation_id, amount, currency):
        """The real release's checks, in its order (wallet main 3b86ebc)."""
        self.release_calls.append((allocation_id, Decimal(amount)))
        self.call_currencies.append(currency)
        _require_positive_release(amount)
        # The row keyed (allocation_id, self.agent_id). The release raises a
        # plain ValueError for one it does not own; only the status read
        # raises the declared NotFound.
        record = self.allocations.get(allocation_id)
        if record is None:
            raise ValueError("delegated allocation is not owned by this wallet")
        if self.release_error is not None and not self.pay_then_raise:
            raise self.release_error
        if _currency_value(currency) != record["currency"]:
            raise ValueError("delegated allocation currency does not match")
        if self._has_child(allocation_id) and not record["released"]:
            raise FakeRequiresFencing("durably provisioned delegated child requires a child-fencing release")
        if record["released"]:
            if record["released_amount"] != Decimal(amount):
                raise ValueError("delegated allocation release amount does not match")
        elif Decimal(amount) > record["amount"]:
            raise ValueError("delegated allocation release exceeds held amount")
        else:
            # One transaction: credit and mark released, keyed by allocation.
            # The balance key is the given currency normalized to this
            # wallet's own key type, as the real release normalizes it.
            credited = Decimal(amount) if self.credit_amount is None else self.credit_amount
            self._balances[self._own_currency_key(currency)]["main"] += credited
            self.credits.append(credited)
            record["released"] = True
            record["released_amount"] = credited
        if self.release_error is not None:
            raise self.release_error
        return self.release_returns

    def _status_record(self, allocation_id, agent_id) -> DelegatedAllocationStatus:
        record = self._allocation(allocation_id, agent_id)
        if self.ledger_inconsistent:
            raise FakeLedgerInconsistent(f"allocation {allocation_id} disagrees with its child row")
        return DelegatedAllocationStatus(
            allocation_id=allocation_id,
            agent_id=agent_id,
            released=record["released"],
            amount=record["released_amount"] if record["released"] else record["amount"],
            currency=record["currency"],
            durable_child=self._has_child(allocation_id),
        )

    async def delegated_allocation_status(self, *, allocation_id, agent_id):
        self.status_calls.append((allocation_id, agent_id))
        if self.status_errors:
            error = self.status_errors.pop(0)
            if error is not None:
                raise error
        if self.status_error is not None:
            raise self.status_error
        if self.status_override is not None:
            return self.status_override
        return self._status_record(allocation_id, agent_id)


class ZeroCloseSettlementWallet(SettlementWallet):
    """Also declares ``close_spent_delegated_allocation`` (#16 item 3)."""

    kestrel_delegated_settlement_capability = ZERO_CLOSE_CAPABILITY

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.close_spent_error: Optional[BaseException] = None
        self.close_spent_returns: Any = None

    async def close_spent_delegated_allocation(self, *, allocation_id, currency):
        """Part A item 3, checks (i)-(vi) in order; nothing is credited."""
        self.close_spent_calls.append(allocation_id)
        self.call_currencies.append(currency)
        if self.close_spent_error is not None:
            raise self.close_spent_error
        record = self._allocation(allocation_id, self.agent_id)              # (i)
        if _currency_value(currency) != record["currency"]:                   # (ii)
            raise FakeCurrencyMismatch(f"allocation {allocation_id} is held in {record['currency']}")
        if self.ledger_inconsistent:                                          # (iii)
            raise FakeLedgerInconsistent(f"allocation {allocation_id} disagrees with its child row")
        if not record["released"]:
            if self._has_child(allocation_id):                               # (iv)
                raise FakeRequiresFencing("a held allocation with a durable child needs the fence")
            record["released"] = True                                         # (v)
            record["released_amount"] = Decimal("0")
        if self.close_spent_returns is not None:
            return self.close_spent_returns
        return self._status_record(allocation_id, self.agent_id)              # (v)/(vi)


class FencingSettlementWallet(SettlementWallet):
    """Declares that its capability covers the child-fencing release."""

    kestrel_delegated_settlement_capability = replace(
        SETTLEMENT_CAPABILITY, child_fencing_release=True,
    )

    async def release_and_fence_delegated_child_wallet(self, *, allocation_id, currency):
        raise AssertionError("PR-A never settles through the fencing release")


class DepositLedgerSettlement:
    """Mixin: a ledger whose ``deposit`` is its credit, declaring settlement.

    Like ``SettlementWallet`` it is one creditor (``agent_id``, required) and
    has only the allocations it holds: ``seed_allocation`` records one it
    reserved. ``release_delegated_allocation`` makes that allocation's one
    credit through ``deposit`` and marks it released when that returns True,
    with the real release's refusals. The status read raises the declared
    NotFound for an allocation it does not hold, or one keyed to another
    agent, and otherwise reports ``settlement_released``; a ledger whose
    credit is a native write overrides that to read the write back, as a
    real wallet's status does. It never provisions a durable child wallet,
    so ``durable_child`` is always False.
    """

    kestrel_delegated_settlement_capability = SETTLEMENT_CAPABILITY
    #: The creditor's DID; a subclass or instance must set it.
    agent_id: Optional[str] = None

    def _held_allocations(self) -> dict[str, tuple[Decimal, str]]:
        return vars(self).setdefault("_ledger_allocations", {})

    def _released_allocations(self) -> dict:
        return vars(self).setdefault("_settled_allocations", {})

    def seed_allocation(self, allocation_id: str, amount: Decimal, currency: str = "FIL") -> None:
        """Record an allocation this ledger reserved for its own ``agent_id``."""
        _require_creditor(self)
        self._held_allocations()[allocation_id] = (Decimal(amount), currency)

    def _held(self, allocation_id: str, agent_id: str) -> tuple[Decimal, str]:
        held = (
            self._held_allocations().get(allocation_id)
            if agent_id == self.agent_id else None
        )
        if held is None:
            raise FakeAllocationNotFound(
                f"no delegated allocation {allocation_id} for {agent_id}"
            )
        return held

    async def release_delegated_allocation(self, *, allocation_id, amount, currency):
        _require_creditor(self)
        _require_positive_release(amount)
        held = self._held_allocations().get(allocation_id)
        if held is None:
            raise ValueError("delegated allocation is not owned by this wallet")
        if _currency_value(currency) != held[1]:
            raise ValueError("delegated allocation currency does not match")
        released = await self.settlement_released(allocation_id)
        if released is not None:
            if released[0] != Decimal(amount):
                raise ValueError("delegated allocation release amount does not match")
            return True
        if Decimal(amount) > held[0]:
            raise ValueError("delegated allocation release exceeds held amount")
        credited = await self.deposit(
            amount, currency, to_audit=False, memo=f"delegated release {allocation_id}",
        )
        if credited is not True:
            return False
        self._released_allocations()[allocation_id] = (
            Decimal(amount), _currency_value(currency),
        )
        return True

    async def settlement_released(self, allocation_id) -> Optional[tuple[Decimal, str]]:
        return self._released_allocations().get(allocation_id)

    async def delegated_allocation_status(self, *, allocation_id, agent_id):
        held_amount, held_currency = self._held(allocation_id, agent_id)
        released = await self.settlement_released(allocation_id)
        return DelegatedAllocationStatus(
            allocation_id=allocation_id,
            agent_id=agent_id,
            released=released is not None,
            amount=released[0] if released is not None else held_amount,
            currency=released[1] if released is not None else held_currency,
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
