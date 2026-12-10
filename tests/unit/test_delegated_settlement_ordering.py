"""The core ordering rule for delegated settlement (#4328 PR-A, ct-4328-3 Part C).

One obligation, keyed ``(allocation_id, creditor agent_id)``, goes through one
settlement pass in this order: leaf-first (``awaiting_child_settlement``),
(1) the wallet's status read, (2) released, (3) held with a durable child, (4)
held without one, (5) at most one mutating call and exactly one fresh status
read. Every deferral carries exactly one reason from a CLOSED set, and every
operator_conflict_hold one source tag. The NotFound class is the one the
wallet's capability declares (rv-4328-17).

Each reason and each source tag is produced here from a fixture through its
named source. Every wallet is a fake modelling kestrel-feature-wallet#16
(``tests/utils/settlement_wallet.py``); a test against a real wallet is owed
by #4328 PR-B or the wallet PR.
"""

from __future__ import annotations

import ast
import asyncio
import sqlite3
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from kestrel_sovereign import server
from kestrel_sovereign.multi_agent.agent_manager import AgentManager
from kestrel_sovereign.spawn import delegated_obligations as obligations_module
from kestrel_sovereign.spawn.delegated_obligations import (
    DEFER_AWAITING_CHILD_SETTLEMENT,
    DEFER_FENCE_FAILED_RETRYING,
    DEFER_OPERATOR_CONFLICT_HOLD,
    DEFER_READ_UNAVAILABLE_RETRYING,
    DEFER_REQUIRES_CHILD_FENCING_RELEASE,
    DEFER_REQUIRES_WALLET_ZERO_CLOSE,
    DEFERRAL_REASONS,
    HOLD_SOURCES,
    READ_UNAVAILABLE_AGE_BOUND,
    READ_UNAVAILABLE_PASS_BOUND,
    SETTLEMENT_PASS_MIN_INTERVAL,
    SETTLEMENT_TRIGGERS,
    SKIPPED_CHANGED_DURING_PASS,
    SKIPPED_CREDITOR_NOT_LIVE,
    SKIPPED_MIN_INTERVAL,
    SKIPPED_OPERATOR_CONFLICT_HOLD,
    SOURCE_ALLOCATION_NOT_FOUND,
    SOURCE_AMOUNT_MISMATCH,
    SOURCE_CALL_RETURNED_STILL_HELD,
    SOURCE_FENCE_BOUND_EXCEEDED,
    SOURCE_RELEASE_REJECTED,
    SOURCE_STATUS_READ_ERROR,
    SOURCE_STATUS_READ_UNAVAILABLE,
    STATE_DEFERRED,
    STATE_OPEN,
    TRIGGER_DEBTOR_RELEASE,
    TRIGGER_OPERATOR,
    DelegatedObligationStore,
    DelegatedRefundHeld,
    DelegatedRefundObligation,
)
from kestrel_sovereign.spawn.delegated_wallet import (
    REFUSAL_CLOSE_SPENT_CONTRACT_MISSING,
    REFUSAL_RELEASE_CONTRACT_MISSING,
    REFUSAL_NOT_FOUND_CLASS_INVALID,
    REFUSAL_NOT_FOUND_CLASS_MISSING,
    REFUSAL_NOT_FOUND_CLASS_TOO_BROAD,
    DelegatedAllocationStatus,
    DelegatedSettlementOutcome,
    DelegatedSettlementRefused,
    classify_status_read_error,
    is_read_unavailable_error,
    settle_delegated_allocation,
)
from tests.unit.test_delegated_settlement import (
    _CREDITOR,
    _held,
    _mandate,
    _only_obligation,
    _refusal,
)
from tests.utils.settlement_wallet import (
    SETTLEMENT_CAPABILITY,
    DepositLedgerSettlement,
    FakeAllocationNotFound,
    FakeLedgerInconsistent,
    FakeRequiresFencing,
    PlainWallet,
    SettlementWallet,
    ZeroCloseSettlementWallet,
)

_REPO = Path(__file__).resolve().parents[2]
_START = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)


class _Clock:
    def __init__(self, now: datetime = _START) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta


def _clocked(manager: AgentManager, clock: _Clock | None = None) -> _Clock:
    clock = clock or _Clock()
    manager._settlement_now = clock
    return clock


def _sqlite_error(code: int, message: str = "a wallet read failed") -> sqlite3.OperationalError:
    error = sqlite3.OperationalError(message)
    error.sqlite_errorcode = code
    return error


def _real_busy(tmp_path) -> sqlite3.OperationalError:
    """A genuine SQLITE_BUSY: a reader with no busy timeout behind a writer."""
    path = tmp_path / "busy-wallet.db"
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("CREATE TABLE allocations (id TEXT)")
    holder.execute("BEGIN EXCLUSIVE")
    reader = sqlite3.connect(path, timeout=0)
    try:
        reader.execute("SELECT * FROM allocations").fetchall()
    except sqlite3.OperationalError as error:
        return error
    finally:
        reader.close()
        holder.execute("ROLLBACK")
        holder.close()
    raise AssertionError("the exclusive writer did not block the reader")


def _wallet(cls=SettlementWallet, *, held="30") -> SettlementWallet:
    wallet = cls(initial_balance=100, agent_id=_CREDITOR)
    wallet.seed_allocation("a1", Decimal(held))
    return wallet


async def _route(wallet, *, remaining="20", held="30"):
    return await settle_delegated_allocation(
        wallet, allocation_id="a1", agent_id=_CREDITOR,
        remaining=Decimal(remaining), held_amount=Decimal(held), currency="FIL",
    )


def _calls(wallet) -> int:
    return len(wallet.release_calls) + len(wallet.close_spent_calls)


def _deferred_to(settlement) -> tuple:
    return (settlement.outcome, settlement.reason, settlement.source)


_DEFERRED = DelegatedSettlementOutcome.DEFERRED
_SETTLED = DelegatedSettlementOutcome.SETTLED


# ---------------------------------------------------------------------------
# The declared NotFound class (rv-4328-17) and the declared zero close
# ---------------------------------------------------------------------------


class _Absent(LookupError):
    """A declared NotFound class whose name says nothing about it."""


class _NotAnException(BaseException):
    pass


def _declaring(**changes):
    class Declaring(ZeroCloseSettlementWallet):
        kestrel_delegated_settlement_capability = replace(
            SETTLEMENT_CAPABILITY, **changes,
        )

    return Declaring(agent_id=_CREDITOR, initial_balance=100)


@pytest.mark.parametrize(
    ("not_found", "reason"),
    [
        (None, REFUSAL_NOT_FOUND_CLASS_MISSING),
        (FakeAllocationNotFound("an instance"), REFUSAL_NOT_FOUND_CLASS_INVALID),
        ("FakeAllocationNotFound", REFUSAL_NOT_FOUND_CLASS_INVALID),
        (_NotAnException, REFUSAL_NOT_FOUND_CLASS_INVALID),
        (ValueError, REFUSAL_NOT_FOUND_CLASS_TOO_BROAD),
        (Exception, REFUSAL_NOT_FOUND_CLASS_TOO_BROAD),
        (BaseException, REFUSAL_NOT_FOUND_CLASS_TOO_BROAD),
    ],
    ids=[
        "missing", "an-instance", "a-name", "not-an-exception", "ValueError",
        "Exception", "BaseException",
    ],
)
def test_a_missing_or_invalid_not_found_declaration_is_refused_by_name(not_found, reason):
    """The capability is incomplete, so budgeted spawns are refused by name,
    exactly as for a missing status call (rv-4328-17 (b))."""
    assert _refusal(_declaring(status_not_found_error=not_found)) == reason


def test_a_declared_not_found_class_is_accepted_whatever_its_name():
    parent = SimpleNamespace(
        agent_id=_CREDITOR, wallet=_declaring(status_not_found_error=_Absent),
        _raw_storage=SimpleNamespace(backend_type="sqlite"),
    )
    AgentManager()._validate_budget_precondition(parent, _mandate())


def test_a_declared_zero_close_the_wallet_does_not_have_is_refused_by_name():
    class FlagOnly(SettlementWallet):
        kestrel_delegated_settlement_capability = replace(
            SETTLEMENT_CAPABILITY, close_spent_allocation=True,
        )

    assert _refusal(FlagOnly(agent_id=_CREDITOR, initial_balance=100)) == REFUSAL_CLOSE_SPENT_CONTRACT_MISSING


@pytest.mark.asyncio
async def test_a_spawn_needs_the_reserve_and_settlement_needs_only_the_release():
    """A spawn takes its hold through ``reserve_delegated_allocation``, so a
    declaration without it is refused by name. Settling an existing hold
    needs only the status read and the release."""

    class NoReserve(DepositLedgerSettlement, PlainWallet):
        pass

    wallet = NoReserve(initial_balance=100, agent_id=_CREDITOR)
    assert _refusal(wallet) == REFUSAL_RELEASE_CONTRACT_MISSING
    # The hold it settles is one this ledger holds for its own creditor.
    wallet.seed_allocation("a1", Decimal("10"))
    settlement = await settle_delegated_allocation(
        wallet, allocation_id="a1", agent_id=_CREDITOR, remaining=Decimal("4"),
        held_amount=Decimal("10"), currency="FIL",
    )
    assert settlement.outcome is _SETTLED
    assert wallet.deposits == [(Decimal("4"), "delegated release a1")]


@pytest.mark.asyncio
async def test_a_spawn_on_an_incomplete_declaration_is_refused_before_any_allocation(tmp_path):
    from unittest.mock import AsyncMock

    wallet = _declaring(status_not_found_error=ValueError)
    wallet.reserve_delegated_allocation = AsyncMock(
        side_effect=AssertionError("no allocation may be taken")
    )
    parent = SimpleNamespace(
        agent_id=_CREDITOR, wallet=wallet,
        _raw_storage=SimpleNamespace(backend_type="sqlite"),
    )
    manager = AgentManager(base_data_dir=tmp_path)
    manager._agents["Creditor"] = parent
    manager._agent_names[_CREDITOR] = "Creditor"
    manager._admit_agent_operation = AsyncMock(
        side_effect=AssertionError("no spawn may be admitted")
    )
    with pytest.raises(DelegatedSettlementRefused) as refused:
        await manager.spawn_agent("Debtor", parent, _mandate())
    assert refused.value.reason == REFUSAL_NOT_FOUND_CLASS_TOO_BROAD
    wallet.reserve_delegated_allocation.assert_not_awaited()
    assert manager._child_budgets == {}


# ---------------------------------------------------------------------------
# Classifying a status-read error: declared NotFound first, then (f)
# ---------------------------------------------------------------------------


class DelegatedAllocationNotFound(RuntimeError):
    """Named like the wallet's NotFound, but not the class it declares."""


@pytest.mark.parametrize(
    ("error", "route"),
    [
        (FakeAllocationNotFound("boom"), (DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_ALLOCATION_NOT_FOUND)),
        # Name and message say "not found"; the declared class does not.
        (
            DelegatedAllocationNotFound("delegated allocation not found"),
            (DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_ERROR),
        ),
        # No bare ValueError stands in for NotFound.
        (ValueError("allocation not found"), (DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_ERROR)),
        (FakeLedgerInconsistent("drift"), (DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_ERROR)),
        (_sqlite_error(sqlite3.SQLITE_BUSY), (DEFER_READ_UNAVAILABLE_RETRYING, None)),
        (_sqlite_error(sqlite3.SQLITE_LOCKED), (DEFER_READ_UNAVAILABLE_RETRYING, None)),
        # An extended code is classified by its base code.
        (_sqlite_error(517), (DEFER_READ_UNAVAILABLE_RETRYING, None)),
        (OSError("disk unreachable"), (DEFER_READ_UNAVAILABLE_RETRYING, None)),
        # A timeout acquiring the wallet's balance lock.
        (TimeoutError(), (DEFER_READ_UNAVAILABLE_RETRYING, None)),
        # The message says locked; the code does not: never by text.
        (
            _sqlite_error(sqlite3.SQLITE_ERROR, "database is locked"),
            (DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_ERROR),
        ),
        # A runtime without sqlite_errorcode fails closed to (e).
        (
            sqlite3.OperationalError("database is locked"),
            (DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_ERROR),
        ),
    ],
    ids=[
        "declared-not-found", "named-like-not-found", "bare-value-error",
        "ledger-inconsistent", "busy", "locked", "busy-snapshot", "oserror",
        "lock-timeout", "locked-message-only", "no-errorcode",
    ],
)
def test_a_status_read_error_is_classified_by_declared_type_and_base_code(error, route):
    assert classify_status_read_error(error, FakeAllocationNotFound) == route


def test_the_declared_not_found_class_is_tested_before_f(tmp_path):
    """A declared class that is also an ``OSError`` is NotFound, not (f)."""

    class GoneFromDisk(OSError):
        pass

    assert is_read_unavailable_error(GoneFromDisk())
    assert classify_status_read_error(GoneFromDisk(), GoneFromDisk) == (
        DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_ALLOCATION_NOT_FOUND,
    )


def test_a_genuine_sqlite_busy_is_read_unavailable(tmp_path):
    error = _real_busy(tmp_path)
    assert error.sqlite_errorcode & 0xFF == sqlite3.SQLITE_BUSY
    assert classify_status_read_error(error, FakeAllocationNotFound) == (
        DEFER_READ_UNAVAILABLE_RETRYING, None,
    )


# ---------------------------------------------------------------------------
# (1) The status read: no status-read error leads to a release call
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "route"),
    [
        (FakeAllocationNotFound("no allocation a1"), (_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_ALLOCATION_NOT_FOUND)),
        (FakeLedgerInconsistent("drift"), (_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_ERROR)),
        (KeyError("anything else"), (_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_ERROR)),
        (_sqlite_error(sqlite3.SQLITE_BUSY), (_DEFERRED, DEFER_READ_UNAVAILABLE_RETRYING, None)),
    ],
    ids=["not-found", "ledger-inconsistent", "other", "busy"],
)
async def test_1_a_status_read_error_routes_without_a_release_call(error, route):
    wallet = _wallet(ZeroCloseSettlementWallet)
    wallet.status_error = error
    settlement = await _route(wallet)
    assert _deferred_to(settlement) == route
    assert _calls(wallet) == 0
    assert len(wallet.status_calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("declaration", ["no-longer-a-capability", "too-broad"])
async def test_1_a_wallet_whose_declaration_is_gone_or_incomplete_is_a_status_read_error(
    declaration,
):
    """No complete declaration, no status read to make: the obligation is
    held (``status_read_error``) and nothing is read or called."""
    if declaration == "no-longer-a-capability":
        class Withdrawn(SettlementWallet):
            kestrel_delegated_settlement_capability = None

        wallet = _wallet(Withdrawn)
    else:
        wallet = _declaring(status_not_found_error=Exception)
        wallet.seed_allocation("a1", Decimal("30"))
    settlement = await _route(wallet)
    assert _deferred_to(settlement) == (_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_ERROR)
    assert wallet.status_calls == [] and _calls(wallet) == 0


@pytest.mark.asyncio
async def test_1_a_malformed_status_record_is_a_status_read_error():
    wallet = _wallet()
    wallet.status_override = DelegatedAllocationStatus(
        allocation_id="a1", agent_id=_CREDITOR, released="yes",
        amount=Decimal("20"), currency="FIL", durable_child=False,
    )
    settlement = await _route(wallet)
    assert _deferred_to(settlement) == (_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_ERROR)
    assert _calls(wallet) == 0


# ---------------------------------------------------------------------------
# (2) Released: no release method is called
# ---------------------------------------------------------------------------


def _released(wallet, amount, currency="FIL", *, child=False):
    record = wallet.allocations["a1"]
    record.update(released=True, released_amount=Decimal(amount), currency=currency)
    wallet.durable_child = child


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("amount", "currency", "remaining", "route"),
    [
        ("20", "FIL", "20", (_SETTLED, None, None)),
        ("0", "FIL", "0", (_SETTLED, None, None)),
        ("19", "FIL", "20", (_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_AMOUNT_MISMATCH)),
        ("20", "USDC", "20", (_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_AMOUNT_MISMATCH)),
    ],
    ids=["equal", "zero-close", "other-amount", "other-currency"],
)
async def test_2b_a_released_plain_allocation_must_equal_the_obligation(
    amount, currency, remaining, route,
):
    wallet = _wallet(ZeroCloseSettlementWallet)
    _released(wallet, amount, currency)
    settlement = await _route(wallet, remaining=remaining)
    assert _deferred_to(settlement) == route
    assert _calls(wallet) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("amount", "currency", "route"),
    [
        # The child's unspent balance at fence time: no comparison with remaining.
        ("7", "FIL", (_SETTLED, None, None)),
        ("30", "FIL", (_SETTLED, None, None)),
        ("31", "FIL", (_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_AMOUNT_MISMATCH)),
        ("7", "USDC", (_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_AMOUNT_MISMATCH)),
    ],
    ids=["below-remaining", "the-held-amount", "above-held", "other-currency"],
)
async def test_2a_a_released_durable_child_settles_on_its_recorded_amount(amount, currency, route):
    wallet = _wallet()
    _released(wallet, amount, currency, child=True)
    settlement = await _route(wallet, remaining="20", held="30")
    assert _deferred_to(settlement) == route
    assert _calls(wallet) == 0


# ---------------------------------------------------------------------------
# (3) and (4) Held
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_3_a_held_durable_child_defers_for_its_fencing_release():
    wallet = _wallet(ZeroCloseSettlementWallet)
    wallet.durable_child = True
    for remaining in ("20", "0"):
        settlement = await _route(wallet, remaining=remaining)
        assert _deferred_to(settlement) == (_DEFERRED, DEFER_REQUIRES_CHILD_FENCING_RELEASE, None)
    assert _calls(wallet) == 0


@pytest.mark.asyncio
async def test_4_nothing_remaining_without_a_declared_zero_close_defers_and_never_releases_zero():
    """Never ``amount=0`` to the plain release; a method that merely exists
    is inference, not a declaration."""
    wallet = _wallet()

    async def close_spent_delegated_allocation(**_kwargs):
        raise AssertionError("an undeclared close is never called")

    wallet.close_spent_delegated_allocation = close_spent_delegated_allocation
    settlement = await _route(wallet, remaining="0")
    assert _deferred_to(settlement) == (_DEFERRED, DEFER_REQUIRES_WALLET_ZERO_CLOSE, None)
    assert wallet.release_calls == []
    assert wallet.allocations["a1"]["released"] is False


@pytest.mark.asyncio
async def test_4_nothing_remaining_with_a_declared_zero_close_closes_it():
    wallet = _wallet(ZeroCloseSettlementWallet)
    settlement = await _route(wallet, remaining="0")
    assert settlement.outcome is _SETTLED
    assert (wallet.release_calls, wallet.close_spent_calls) == ([], ["a1"])
    assert wallet.credits == [] and wallet.get_balance() == Decimal("100")
    assert len(wallet.status_calls) == 2


@pytest.mark.asyncio
async def test_4_something_remaining_releases_exactly_that():
    wallet = _wallet(ZeroCloseSettlementWallet)
    settlement = await _route(wallet, remaining="20")
    assert settlement.outcome is _SETTLED
    assert (wallet.release_calls, wallet.close_spent_calls) == ([("a1", Decimal("20"))], [])
    assert wallet.credits == [Decimal("20")]


# ---------------------------------------------------------------------------
# (5) At most one mutating call, then exactly one fresh status read
# ---------------------------------------------------------------------------


async def _five(wallet, *, remaining="20"):
    settlement = await _route(wallet, remaining=remaining)
    assert _calls(wallet) == 1, "a second mutating call in one pass"
    assert len(wallet.status_calls) == 2, "not exactly one fresh status read"
    return settlement


@pytest.mark.asyncio
@pytest.mark.parametrize("returns", [True, False, None], ids=["true", "false", "none"])
async def test_5a_released_by_the_call_settles_whatever_it_returned(returns):
    wallet = _wallet()
    wallet.release_returns = returns
    assert (await _five(wallet)).outcome is _SETTLED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [RuntimeError("ack lost"), ValueError("odd"), _sqlite_error(sqlite3.SQLITE_BUSY)],
    ids=["runtime-error", "value-error", "busy"],
)
async def test_5a_a_call_that_raised_after_committing_settles(error):
    wallet = _wallet()
    wallet.release_error = error
    wallet.pay_then_raise = True
    assert (await _five(wallet)).outcome is _SETTLED
    assert wallet.credits == [Decimal("20")]


@pytest.mark.asyncio
async def test_5a_released_with_another_amount_after_the_call_is_amount_mismatch():
    wallet = _wallet()
    wallet.credit_amount = Decimal("19")
    assert _deferred_to(await _five(wallet)) == (
        _DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_AMOUNT_MISMATCH,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["release", "close_spent"])
async def test_5b_a_raising_plain_call_with_a_durable_child_defers_for_fencing(call):
    """The read showed no durable child; the call raised; the fresh read
    shows one. The plain path was wrong: no further call this pass."""
    wallet = _wallet(ZeroCloseSettlementWallet)

    def appear_child_and_raise():
        wallet.durable_child = True
        raise FakeRequiresFencing("a durable child appeared")

    if call == "release":
        async def release(**kwargs):
            wallet.release_calls.append((kwargs["allocation_id"], kwargs["amount"]))
            appear_child_and_raise()

        wallet.release_delegated_allocation = release
        remaining = "20"
    else:
        async def close(**kwargs):
            wallet.close_spent_calls.append(kwargs["allocation_id"])
            appear_child_and_raise()

        wallet.close_spent_delegated_allocation = close
        remaining = "0"
    settlement = await _five(wallet, remaining=remaining)
    assert _deferred_to(settlement) == (_DEFERRED, DEFER_REQUIRES_CHILD_FENCING_RELEASE, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("conflict"), ValueError("rejected"), FakeLedgerInconsistent("x"),
        _sqlite_error(sqlite3.SQLITE_BUSY), TimeoutError("balance lock"),
    ],
    ids=["runtime-error", "value-error", "named", "busy", "lock-timeout"],
)
async def test_5c_a_raising_call_left_held_is_release_rejected_whatever_raised(error):
    """(5)(c), whatever the exception's type or message, including a
    SQLITE_BUSY or lock timeout from the mutating call (N6c)."""
    wallet = _wallet()
    wallet.release_error = error
    assert _deferred_to(await _five(wallet)) == (
        _DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_RELEASE_REJECTED,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["release", "close_spent"])
async def test_5d_a_call_that_returned_and_left_it_held_is_call_returned_still_held(call):
    wallet = _wallet(ZeroCloseSettlementWallet)
    if call == "release":
        async def release(**kwargs):
            wallet.release_calls.append((kwargs["allocation_id"], kwargs["amount"]))
            return True

        wallet.release_delegated_allocation = release
        remaining = "20"
    else:
        async def close(**kwargs):
            wallet.close_spent_calls.append(kwargs["allocation_id"])
            # A record claiming release; the wallet's own read says held.
            return DelegatedAllocationStatus(
                allocation_id="a1", agent_id=_CREDITOR, released=True,
                amount=Decimal("0"), currency="FIL", durable_child=False,
            )

        wallet.close_spent_delegated_allocation = close
        remaining = "0"
    assert _deferred_to(await _five(wallet, remaining=remaining)) == (
        _DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_CALL_RETURNED_STILL_HELD,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "route"),
    [
        (FakeAllocationNotFound("gone"), (_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_ALLOCATION_NOT_FOUND)),
        (FakeLedgerInconsistent("drift"), (_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_ERROR)),
    ],
    ids=["not-found", "other"],
)
async def test_5e_a_fresh_read_error_outside_f_is_held(error, route):
    wallet = _wallet()
    wallet.status_errors = [None, error]
    assert _deferred_to(await _five(wallet)) == route


@pytest.mark.asyncio
async def test_5f_a_fresh_read_that_is_unavailable_defers_and_counts():
    wallet = _wallet()
    wallet.status_errors = [None, _sqlite_error(sqlite3.SQLITE_LOCKED)]
    settlement = await _five(wallet)
    assert _deferred_to(settlement) == (_DEFERRED, DEFER_READ_UNAVAILABLE_RETRYING, None)
    assert settlement.read_unavailable_at == "after_call"
    # Nothing settled, nothing recorded as conflict: the call committed, but
    # only a later read may say so.
    assert wallet.credits == [Decimal("20")]


@pytest.mark.asyncio
async def test_5_routes_on_the_fresh_read_not_on_the_first():
    """The first read said held; the call raised after committing; only the
    fresh read knows it settled."""
    wallet = _wallet()
    wallet.release_error = RuntimeError("acknowledgement lost")
    wallet.pay_then_raise = True
    first = []
    read = wallet.delegated_allocation_status

    async def observed(**kwargs):
        status = await read(**kwargs)
        first.append(status.released)
        return status

    wallet.delegated_allocation_status = observed
    assert (await _five(wallet)).outcome is _SETTLED
    assert first == [False, True]


# ---------------------------------------------------------------------------
# Through the manager: every reason and source tag from its named source
# ---------------------------------------------------------------------------


async def _release(manager):
    """The debtor's release: commit the pointer, run its settlement pass."""
    try:
        await manager._release_child_budget("Debtor")
    except DelegatedRefundHeld:
        pass
    return _only_obligation(manager)


def _reason(record):
    return (record.state, record.reason, record.source)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arrange", "spend", "expected"),
    [
        (lambda w: setattr(w, "durable_child", True), "10",
         (STATE_DEFERRED, DEFER_REQUIRES_CHILD_FENCING_RELEASE, None)),
        (lambda w: None, "30",
         (STATE_DEFERRED, DEFER_REQUIRES_WALLET_ZERO_CLOSE, None)),
        (lambda w: setattr(w, "status_error", _sqlite_error(sqlite3.SQLITE_BUSY)), "10",
         (STATE_DEFERRED, DEFER_READ_UNAVAILABLE_RETRYING, None)),
        (lambda w: setattr(w, "credit_amount", Decimal("1")), "10",
         (STATE_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_AMOUNT_MISMATCH)),
        (lambda w: setattr(w, "release_error", RuntimeError("no")), "10",
         (STATE_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_RELEASE_REJECTED)),
        (lambda w: setattr(w, "release_returns", True) or setattr(
            w, "release_delegated_allocation", _returns_without_release(w)), "10",
         (STATE_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_CALL_RETURNED_STILL_HELD)),
        (lambda w: setattr(w, "ledger_inconsistent", True), "10",
         (STATE_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_ERROR)),
        (lambda w: w.allocations.clear(), "10",
         (STATE_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_ALLOCATION_NOT_FOUND)),
    ],
    ids=[
        "requires_child_fencing_release", "requires_wallet_zero_close",
        "read_unavailable_retrying", "amount_mismatch", "release_rejected",
        "call_returned_still_held", "status_read_error", "allocation_not_found",
    ],
)
async def test_the_debtors_release_records_each_reason_and_source(
    tmp_path, arrange, spend, expected,
):
    wallet = SettlementWallet(initial_balance=100, agent_id=_CREDITOR)
    manager, wallet, _delegated = await _held(tmp_path, wallet, spend=spend)
    _clocked(manager)
    arrange(wallet)
    record = await _release(manager)
    assert _reason(record) == expected
    assert record.first_deferred_at == _START.isoformat()
    assert "Debtor" not in manager._child_budgets
    reasons = manager.delegated_obligation_report()["reasons"]
    assert reasons[expected[1]]["count"] == 1


def _returns_without_release(wallet):
    async def release(**kwargs):
        wallet.release_calls.append((kwargs["allocation_id"], kwargs["amount"]))
        return True

    return release


def _obligation(debtor, creditor, *, allocation, amount="5", held="10", **changes):
    return DelegatedRefundObligation(
        allocation_id=allocation, creditor_agent_id=creditor, creditor_did=creditor,
        creditor_name=creditor.rsplit(":", 1)[-1], debtor_name=debtor.rsplit(":", 1)[-1],
        debtor_did=debtor, allocation_amount=held, currency="FIL", state=STATE_OPEN,
        amount=amount, **changes,
    )


_G, _P, _C = "did:test:G", "did:test:P", "did:test:C"


def _family(tmp_path, *, live=(_G, _P)):
    """G is owed P's refund; P is owed C's (C-4). Wallets for the live ones."""
    manager = AgentManager(base_data_dir=tmp_path)
    clock = _clocked(manager)
    wallets = {}
    for did, allocation in ((_G, "p-from-g"), (_P, "c-from-p")):
        wallet = SettlementWallet(initial_balance=100, agent_id=did)
        wallet.seed_allocation(allocation, Decimal("10"))
        wallets[did] = wallet
        if did in live:
            name = did.rsplit(":", 1)[-1]
            manager._agents[name] = SimpleNamespace(agent_id=did, wallet=wallet)
            manager._agent_names[did] = name
    store = manager._delegated_obligations()
    store.record(_obligation(_P, _G, allocation="p-from-g"))
    store.record(_obligation(_C, _P, allocation="c-from-p"))
    return manager, clock, wallets


@pytest.mark.asyncio
async def test_awaiting_child_settlement_from_a_parent_whose_child_obligation_is_open(tmp_path):
    """C-4: P's refund to G waits for C's refund to P. While C's stays open
    (here P is not live to take it), P's is deferred before (1): no read and
    no call on G's wallet."""
    manager, _clock, wallets = _family(tmp_path, live=(_G,))
    settlement_pass = await manager.settle_open_delegated_obligations("G")
    outcomes = {result.allocation_id: result for result in settlement_pass.results}
    assert outcomes["c-from-p"].skipped_because == SKIPPED_CREDITOR_NOT_LIVE
    assert outcomes["p-from-g"].reason == DEFER_AWAITING_CHILD_SETTLEMENT
    assert wallets[_G].status_calls == [] and wallets[_G].release_calls == []
    report = manager.delegated_obligation_report()
    assert report["reasons"][DEFER_AWAITING_CHILD_SETTLEMENT]["count"] == 1


@pytest.mark.asyncio
async def test_leaf_first_settles_the_child_obligation_before_the_parents_in_one_pass(tmp_path):
    manager, _clock, wallets = _family(tmp_path)
    order = []
    for did, wallet in wallets.items():
        read = wallet.delegated_allocation_status

        async def observed(*, allocation_id, agent_id, read=read):
            order.append(allocation_id)
            return await read(allocation_id=allocation_id, agent_id=agent_id)

        wallet.delegated_allocation_status = observed
    settlement_pass = await manager.settle_open_delegated_obligations("G")
    assert [result.outcome for result in settlement_pass.results] == ["settled", "settled"]
    assert order[0] == "c-from-p" and order[-1] == "p-from-g"
    assert manager._delegated_obligations().obligations() == []


@pytest.mark.asyncio
async def test_the_debtors_release_waits_for_an_open_obligation_owed_to_it(tmp_path):
    """Through the debtor's own release: an open obligation owed to the
    debtor defers its refund ``awaiting_child_settlement`` before (1)."""
    manager, wallet, delegated = await _held(tmp_path)
    _clocked(manager)
    manager._delegated_obligations().record(
        _obligation("did:test:grandchild", "did:test:debtor", allocation="owed-to-debtor"),
    )
    await manager._release_child_budget("Debtor")
    record = manager._delegated_obligations().get(
        delegated.allocation.allocation_id, _CREDITOR,
    )
    assert record.reason == DEFER_AWAITING_CHILD_SETTLEMENT
    assert wallet.status_calls == [] and wallet.release_calls == []


# ---------------------------------------------------------------------------
# The (f) bound: durable, restart-proof, 3 passes or 24 hours
# ---------------------------------------------------------------------------


def _restart(tmp_path, wallet, clock):
    manager = AgentManager(base_data_dir=tmp_path)
    manager._agents["Creditor"] = SimpleNamespace(agent_id=_CREDITOR, wallet=wallet)
    manager._agent_names[_CREDITOR] = "Creditor"
    _clocked(manager, clock)
    return manager


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["status", "after_call"])
async def test_the_f_bound_survives_a_restart_and_holds_on_its_third_pass(tmp_path, where):
    """Three consecutive (f) passes, across two restarts, reach
    operator_conflict_hold (``status_read_unavailable``), whether each (f)
    failure is at (1) or at (5)'s fresh read."""
    manager, wallet, _delegated = await _held(tmp_path)
    clock = _clocked(manager)
    busy = _sqlite_error(sqlite3.SQLITE_BUSY)
    if where == "status":
        wallet.status_error = busy
    else:
        # (1) reads held, the release raises before committing, (5) is (f).
        wallet.release_error = RuntimeError("not committed")
        wallet.status_errors = [None, busy, None, busy, None, busy]
    record = await _release(manager)
    assert (record.reason, record.read_unavailable_streak) == (DEFER_READ_UNAVAILABLE_RETRYING, 1)
    for streak in range(2, READ_UNAVAILABLE_PASS_BOUND + 1):
        clock.advance(SETTLEMENT_PASS_MIN_INTERVAL)
        manager = _restart(tmp_path, wallet, clock)
        await manager.settle_open_delegated_obligations("Creditor")
        record = _only_obligation(manager)
        assert record.read_unavailable_streak == streak
        assert record.read_unavailable_since == _START.isoformat()
    assert _reason(record) == (
        STATE_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_UNAVAILABLE,
    )
    # Held: never read or called again.
    calls = (len(wallet.status_calls), _calls(wallet))
    clock.advance(SETTLEMENT_PASS_MIN_INTERVAL)
    skipped = await _restart(tmp_path, wallet, clock).settle_open_delegated_obligations("Creditor")
    assert [r.skipped_because for r in skipped.results] == [SKIPPED_OPERATOR_CONFLICT_HOLD]
    assert (len(wallet.status_calls), _calls(wallet)) == calls
    report = manager.delegated_obligation_report()
    assert report["hold_sources"][SOURCE_STATUS_READ_UNAVAILABLE] == 1


@pytest.mark.asyncio
async def test_the_f_bound_holds_after_24_hours_of_wall_clock_time(tmp_path):
    manager, wallet, _delegated = await _held(tmp_path)
    clock = _clocked(manager)
    wallet.status_error = _sqlite_error(sqlite3.SQLITE_BUSY)
    await _release(manager)
    clock.advance(READ_UNAVAILABLE_AGE_BOUND)
    await manager.settle_open_delegated_obligations("Creditor")
    record = _only_obligation(manager)
    assert record.read_unavailable_streak == 2 < READ_UNAVAILABLE_PASS_BOUND
    assert _reason(record) == (
        STATE_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_UNAVAILABLE,
    )


@pytest.mark.asyncio
async def test_the_f_streak_resets_once_a_read_no_longer_fails(tmp_path):
    manager, wallet, _delegated = await _held(tmp_path, spend="30")
    clock = _clocked(manager)
    wallet.status_errors = [_sqlite_error(sqlite3.SQLITE_BUSY)]
    record = await _release(manager)
    assert record.read_unavailable_streak == 1
    clock.advance(SETTLEMENT_PASS_MIN_INTERVAL)
    await manager.settle_open_delegated_obligations("Creditor")
    record = _only_obligation(manager)
    # The read worked: the streak is gone, the reason changed, the age kept.
    assert (record.reason, record.read_unavailable_streak, record.read_unavailable_since) == (
        DEFER_REQUIRES_WALLET_ZERO_CLOSE, 0, None,
    )
    assert record.first_deferred_at == _START.isoformat()


# ---------------------------------------------------------------------------
# What triggers a pass, and the minimum interval between passes
# ---------------------------------------------------------------------------


def test_the_minimum_interval_is_a_literal_nonzero_constant():
    assert SETTLEMENT_PASS_MIN_INTERVAL == timedelta(seconds=60)
    assert SETTLEMENT_TRIGGERS == (TRIGGER_DEBTOR_RELEASE, TRIGGER_OPERATOR)


@pytest.mark.asyncio
async def test_a_pass_sooner_than_the_minimum_interval_skips_the_obligation(tmp_path):
    manager, wallet, _delegated = await _held(tmp_path, spend="30")
    clock = _clocked(manager)
    await _release(manager)
    assert len(wallet.status_calls) == 1
    clock.advance(SETTLEMENT_PASS_MIN_INTERVAL - timedelta(seconds=1))
    early = await manager.settle_open_delegated_obligations("Creditor")
    assert [r.skipped_because for r in early.results] == [SKIPPED_MIN_INTERVAL]
    assert len(wallet.status_calls) == 1
    clock.advance(timedelta(seconds=1))
    on_time = await manager.settle_open_delegated_obligations("Creditor")
    assert [r.reason for r in on_time.routed()] == [DEFER_REQUIRES_WALLET_ZERO_CLOSE]
    assert len(wallet.status_calls) == 2


@pytest.mark.asyncio
async def test_each_trigger_logs_its_pass_and_nothing_else_runs_one(tmp_path):
    manager, wallet, _delegated = await _held(tmp_path, spend="30")
    clock = _clocked(manager)
    store = manager._delegated_obligations()
    await _release(manager)
    # Reading health, the report or the store runs no pass.
    manager.agent_release_health()
    server._agent_release_health_check(manager)
    manager.delegated_obligation_report()
    clock.advance(SETTLEMENT_PASS_MIN_INTERVAL)
    await manager.settle_open_delegated_obligations("Creditor")
    passes = store.report(clock())["passes"]
    assert [entry["trigger"] for entry in passes] == [TRIGGER_DEBTOR_RELEASE, TRIGGER_OPERATOR]
    assert len(wallet.status_calls) == 2


def test_a_pass_runs_only_from_its_two_triggers():
    """``_run_delegated_settlement_pass`` is called from exactly the debtor's
    release and the operator's settle request (the caller pin test in
    ``test_agent_resource_release`` pins the same)."""
    source = (_REPO / "kestrel_sovereign" / "multi_agent" / "agent_manager.py").read_text()
    callers = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for inner in ast.walk(node):
                if isinstance(inner, ast.Attribute) and inner.attr == "_run_delegated_settlement_pass":
                    callers.add(node.name)
    assert callers == {"_release_child_budget_entry", "settle_open_delegated_obligations"}


# ---------------------------------------------------------------------------
# (6) The closed set, and the one reporting read
# ---------------------------------------------------------------------------


def test_the_reasons_and_source_tags_are_exactly_the_closed_sets():
    assert DEFERRAL_REASONS == (
        "awaiting_child_settlement", "requires_child_fencing_release",
        "requires_wallet_zero_close", "fence_failed_retrying",
        "read_unavailable_retrying", "operator_conflict_hold",
    )
    assert HOLD_SOURCES == (
        "amount_mismatch", "release_rejected", "call_returned_still_held",
        "status_read_error", "allocation_not_found", "fence_bound_exceeded",
        "status_read_unavailable",
    )


def test_the_report_names_every_reason_and_source_even_at_zero(tmp_path):
    report = DelegatedObligationStore(tmp_path).report(_START)
    assert report["reasons"] == {
        reason: {"count": 0, "oldest_age_seconds": None} for reason in DEFERRAL_REASONS
    }
    assert report["hold_sources"] == {source: 0 for source in HOLD_SOURCES}
    assert (report["open_obligations"], report["passes"], report["obligations"]) == (0, [], [])


@pytest.mark.asyncio
async def test_the_report_counts_ages_and_f_occurrences_and_health_is_that_read(tmp_path):
    manager = AgentManager(base_data_dir=tmp_path)
    clock = _clocked(manager)
    wallet = SettlementWallet(initial_balance=100, agent_id=_CREDITOR)
    manager._agents["Creditor"] = SimpleNamespace(agent_id=_CREDITOR, wallet=wallet)
    manager._agent_names[_CREDITOR] = "Creditor"
    store = manager._delegated_obligations()
    for allocation in ("busy-1", "busy-2", "zero"):
        wallet.seed_allocation(allocation, Decimal("10"))
        store.record(_obligation(
            f"did:test:{allocation}", _CREDITOR, allocation=allocation,
            amount="0" if allocation == "zero" else "5",
        ))
    wallet.status_error = _sqlite_error(sqlite3.SQLITE_BUSY)
    original = wallet.delegated_allocation_status

    async def read(*, allocation_id, agent_id):
        if allocation_id == "zero":
            return wallet._status_record(allocation_id, agent_id)
        return await original(allocation_id=allocation_id, agent_id=agent_id)

    wallet.delegated_allocation_status = read
    await manager.settle_open_delegated_obligations("Creditor")
    clock.advance(timedelta(hours=2))
    report = manager.delegated_obligation_report()
    assert report["reasons"][DEFER_READ_UNAVAILABLE_RETRYING] == {
        "count": 2, "oldest_age_seconds": 7200.0,
    }
    assert report["reasons"][DEFER_REQUIRES_WALLET_ZERO_CLOSE]["count"] == 1
    assert sum(entry["count"] for entry in report["reasons"].values()) == 3
    [entry] = report["passes"]
    assert (entry["trigger"], entry["obligations"], entry["read_unavailable"]) == (
        TRIGGER_OPERATOR, 3, 2,
    )
    # Health reports exactly this read; the stranded list reads from it.
    assert manager.agent_release_health()["delegated_refund_obligations"] == report


@pytest.mark.asyncio
async def test_the_age_is_per_obligation_and_a_reason_change_keeps_it(tmp_path):
    manager, wallet, _delegated = await _held(tmp_path, spend="30")
    clock = _clocked(manager)
    wallet.status_errors = [_sqlite_error(sqlite3.SQLITE_BUSY)]
    await _release(manager)
    clock.advance(timedelta(hours=1))
    await manager.settle_open_delegated_obligations("Creditor")
    clock.advance(timedelta(hours=1))
    record = _only_obligation(manager)
    assert record.reason == DEFER_REQUIRES_WALLET_ZERO_CLOSE
    report = manager.delegated_obligation_report()
    assert report["reasons"][DEFER_REQUIRES_WALLET_ZERO_CLOSE]["oldest_age_seconds"] == 7200.0
    assert report["reasons"][DEFER_READ_UNAVAILABLE_RETRYING]["count"] == 0


def test_no_pr_a_path_produces_fence_failed_retrying_or_fence_bound_exceeded():
    """Both belong to the fence path (#4328 PR-B). In PR-A they are defined
    in the closed sets and named nowhere else in core."""
    package = _REPO / "kestrel_sovereign"
    for name in ("DEFER_FENCE_FAILED_RETRYING", "SOURCE_FENCE_BOUND_EXCEEDED"):
        users = sorted(
            str(path.relative_to(package)) for path in package.rglob("*.py")
            if name in path.read_text()
        )
        assert users == ["spawn/delegated_obligations.py"], (name, users)
    text = (package / "spawn" / "delegated_obligations.py").read_text()
    for name in ("DEFER_FENCE_FAILED_RETRYING", "SOURCE_FENCE_BOUND_EXCEEDED"):
        # Its definition and its place in the closed set: nothing produces it.
        assert text.count(name) == 2, name
    for literal in (DEFER_FENCE_FAILED_RETRYING, SOURCE_FENCE_BOUND_EXCEEDED):
        users = sorted(
            str(path.relative_to(package)) for path in package.rglob("*.py")
            if f'"{literal}"' in path.read_text()
        )
        assert users == ["spawn/delegated_obligations.py"], (literal, users)


@pytest.mark.asyncio
async def test_no_routed_outcome_in_this_file_is_a_fence_reason(tmp_path):
    """Every (1)-(5) scenario above, swept once more: none routes to the
    PR-B fence reasons."""
    produced = set()
    scenarios = [
        lambda w: None,
        lambda w: setattr(w, "durable_child", True),
        lambda w: setattr(w, "release_error", RuntimeError("x")),
        lambda w: (setattr(w, "release_error", RuntimeError("x")), setattr(w, "pay_then_raise", True)),
        lambda w: setattr(w, "status_error", _sqlite_error(sqlite3.SQLITE_BUSY)),
        lambda w: setattr(w, "status_errors", [None, _sqlite_error(sqlite3.SQLITE_BUSY)]),
        lambda w: setattr(w, "status_errors", [None, FakeAllocationNotFound("x")]),
        lambda w: setattr(w, "credit_amount", Decimal("3")),
        lambda w: setattr(w, "ledger_inconsistent", True),
    ]
    for remaining in ("20", "0"):
        for cls in (SettlementWallet, ZeroCloseSettlementWallet):
            for arrange in scenarios:
                wallet = _wallet(cls)
                arrange(wallet)
                settlement = await _route(wallet, remaining=remaining)
                produced.add((settlement.reason, settlement.source))
    assert not {DEFER_FENCE_FAILED_RETRYING, SOURCE_FENCE_BOUND_EXCEEDED} & {
        value for pair in produced for value in pair
    }
    assert obligations_module.DEFER_FENCE_FAILED_RETRYING in DEFERRAL_REASONS


# ---------------------------------------------------------------------------
# One pass over an obligation at a time, and an operator resolve between them
# ---------------------------------------------------------------------------


def _blocking_release(wallet):
    """Hold the wallet's release open: ``entered`` once it is called, and it
    makes its call only once ``go`` is set."""
    entered, go = asyncio.Event(), asyncio.Event()
    original = wallet.release_delegated_allocation

    async def release(**kwargs):
        entered.set()
        await go.wait()
        return await original(**kwargs)

    wallet.release_delegated_allocation = release
    return entered, go


def _open_obligation_owed_to_a_live_creditor(tmp_path, clock=None):
    wallet = SettlementWallet(initial_balance=100, agent_id=_CREDITOR)
    wallet.seed_allocation("a1", Decimal("10"))
    clock = clock or _Clock()
    manager = _restart(tmp_path, wallet, clock)
    manager._delegated_obligations().record(
        _obligation("did:test:debtor", _CREDITOR, allocation="a1", amount="5"),
    )
    return manager, wallet, clock


async def _yield_to_the_loop(times: int = 20) -> None:
    for _ in range(times):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_two_concurrent_operator_passes_make_one_mutating_call(tmp_path):
    """A second settle request (a retry after a timeout, a double submit)
    while the first pass awaits the wallet waits for it, then reads what it
    wrote: one release call, one counted pass, nothing left owed."""
    manager, wallet, _clock = _open_obligation_owed_to_a_live_creditor(tmp_path)
    entered, go = _blocking_release(wallet)
    first = asyncio.create_task(manager.settle_open_delegated_obligations("Creditor"))
    await asyncio.wait_for(entered.wait(), 5)
    second = asyncio.create_task(manager.settle_open_delegated_obligations("Creditor"))
    await _yield_to_the_loop()
    go.set()
    first_pass, second_pass = await asyncio.wait_for(asyncio.gather(first, second), 5)
    assert wallet.release_calls == [("a1", Decimal("5"))]
    assert wallet.credits == [Decimal("5")]
    # The first pass's (1) read and (5) fresh read; the second read nothing.
    assert wallet.status_calls == [("a1", _CREDITOR)] * 2
    assert [result.outcome for result in first_pass.routed()] == ["settled"]
    assert second_pass.results == ()
    # One counted pass for the obligation.
    assert (first_pass.record.obligations, second_pass.record.obligations) == (1, 0)
    assert manager._delegated_obligations().obligations() == []


@pytest.mark.asyncio
async def test_a_second_pass_waits_and_then_keeps_the_minimum_interval(tmp_path):
    """The first pass defers it ((5)(f)); the second, queued behind it,
    skips it under the minimum interval rather than calling again, and the
    (f) streak counts one pass, not two."""
    manager, wallet, _clock = _open_obligation_owed_to_a_live_creditor(tmp_path)
    wallet.release_error = RuntimeError("not committed")
    wallet.status_errors = [None, _sqlite_error(sqlite3.SQLITE_BUSY)]
    entered, go = _blocking_release(wallet)
    first = asyncio.create_task(manager.settle_open_delegated_obligations("Creditor"))
    await asyncio.wait_for(entered.wait(), 5)
    second = asyncio.create_task(manager.settle_open_delegated_obligations("Creditor"))
    await _yield_to_the_loop()
    go.set()
    _first_pass, second_pass = await asyncio.wait_for(asyncio.gather(first, second), 5)
    assert len(wallet.release_calls) == 1
    assert [result.skipped_because for result in second_pass.results] == [SKIPPED_MIN_INTERVAL]
    record = _only_obligation(manager)
    assert (record.reason, record.read_unavailable_streak) == (DEFER_READ_UNAVAILABLE_RETRYING, 1)


@pytest.mark.asyncio
async def test_an_operator_resolve_waits_for_a_pass_in_progress(tmp_path):
    """A resolve during a pass takes effect after it: the pass's deferral is
    not written back over the resolve."""
    manager, wallet, _clock = _open_obligation_owed_to_a_live_creditor(tmp_path)
    wallet.status_errors = [None, OSError("the wallet's volume went away")]
    entered, go = _blocking_release(wallet)
    running = asyncio.create_task(manager.settle_open_delegated_obligations("Creditor"))
    await asyncio.wait_for(entered.wait(), 5)
    resolving = asyncio.create_task(manager.resolve_delegated_obligation("a1", _CREDITOR))
    await _yield_to_the_loop()
    assert not resolving.done(), "the resolve did not wait for the pass in progress"
    go.set()
    settlement_pass = await asyncio.wait_for(running, 5)
    assert [result.reason for result in settlement_pass.routed()] == [
        DEFER_READ_UNAVAILABLE_RETRYING,
    ]
    assert await asyncio.wait_for(resolving, 5) is True
    assert manager._delegated_obligations().obligations() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("found", ["deferred", "settled"])
@pytest.mark.parametrize("meanwhile", ["resolved", "changed"])
async def test_a_pass_never_writes_back_over_a_record_that_changed_while_it_awaited(
    tmp_path, meanwhile, found,
):
    """Another writer outside this manager's lock (a second manager on the
    same host store) resolves or rewrites the obligation while the pass
    awaits the wallet: whether the pass would defer it or settle (remove)
    it, it writes nothing for it, so neither a resolved obligation comes
    back nor another writer's record is overwritten or removed."""
    manager, wallet, clock = _open_obligation_owed_to_a_live_creditor(tmp_path)
    if found == "deferred":
        # (5)(f): the fresh read after the call is unavailable.
        wallet.status_errors = [None, _sqlite_error(sqlite3.SQLITE_BUSY)]
    entered, go = _blocking_release(wallet)
    running = asyncio.create_task(manager.settle_open_delegated_obligations("Creditor"))
    await asyncio.wait_for(entered.wait(), 5)
    other = _restart(tmp_path, wallet, clock)
    other_store = other._delegated_obligations()
    if meanwhile == "resolved":
        assert await other.resolve_delegated_obligation("a1", _CREDITOR) is True
    else:
        current = other_store.get("a1", _CREDITOR)
        other_store.record(replace(current, detail="written by another pass"))
    go.set()
    settlement_pass = await asyncio.wait_for(running, 5)
    assert [result.skipped_because for result in settlement_pass.results] == [
        SKIPPED_CHANGED_DURING_PASS,
    ]
    remaining = manager._delegated_obligations().obligations()
    if meanwhile == "resolved":
        assert remaining == []
    else:
        [record] = remaining
        assert (record.state, record.detail, record.read_unavailable_streak) == (
            STATE_OPEN, "written by another pass", 0,
        )


@pytest.mark.asyncio
async def test_the_debtors_release_leaves_an_obligation_an_operator_resolved_meanwhile(tmp_path):
    """The record a deferred release wrote is resolved by an operator while
    the debtor's release fences the child: the release neither raises nor
    writes it back, and makes no wallet call."""
    manager, wallet, delegated = await _held(tmp_path)
    _clocked(manager)
    store = manager._delegated_obligations()
    store.record(manager._delegated_obligation_pointer(
        "Debtor", delegated, wallet, detail="the debtor's release is deferred",
    ))
    fencing, go = asyncio.Event(), asyncio.Event()
    prepare = delegated.prepare_settlement

    async def held_open():
        fencing.set()
        await go.wait()
        return await prepare()

    delegated.prepare_settlement = held_open
    releasing = asyncio.create_task(manager._release_child_budget("Debtor"))
    await asyncio.wait_for(fencing.wait(), 5)
    assert await manager.resolve_delegated_obligation(
        delegated.allocation.allocation_id, _CREDITOR,
    ) is True
    go.set()
    await asyncio.wait_for(releasing, 5)
    assert store.obligations() == []
    assert wallet.status_calls == [] and _calls(wallet) == 0
    assert "Debtor" not in manager._child_budgets


# ---------------------------------------------------------------------------
# The creditor key: every read and write is keyed (allocation_id, creditor)
# ---------------------------------------------------------------------------


class _Ledger(DepositLedgerSettlement, PlainWallet):
    pass


def _ledger(**seeded) -> _Ledger:
    ledger = _Ledger(initial_balance=100, agent_id=_CREDITOR)
    for allocation_id, held in seeded.items():
        ledger.seed_allocation(allocation_id, Decimal(held))
    return ledger


@pytest.mark.asyncio
@pytest.mark.parametrize("fake", ["settlement-wallet", "deposit-ledger"])
async def test_a_status_read_keyed_to_another_creditor_is_allocation_not_found(fake):
    """#16 filters every allocation row on its own ``agent_id``: a status
    read keyed to another agent finds no row and raises the declared
    NotFound, which core holds as ``allocation_not_found``, calling nothing."""
    if fake == "settlement-wallet":
        wallet = _wallet()

        def credited():
            return wallet.credits
    else:
        wallet = _ledger(a1="30")

        def credited():
            return [amount for amount, _memo in wallet.deposits]
    settlement = await settle_delegated_allocation(
        wallet, allocation_id="a1", agent_id="did:test:debtor",
        remaining=Decimal("20"), held_amount=Decimal("30"), currency="FIL",
    )
    assert _deferred_to(settlement) == (
        _DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_ALLOCATION_NOT_FOUND,
    )
    assert credited() == []
    # Keyed to its own creditor, the same allocation settles.
    assert (await _route(wallet)).outcome is _SETTLED
    assert credited() == [Decimal("20")]


@pytest.mark.asyncio
async def test_a_deposit_ledger_holds_an_allocation_it_never_reserved():
    settlement = await _route(_ledger())
    assert _deferred_to(settlement) == (
        _DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_ALLOCATION_NOT_FOUND,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fake", ["settlement-wallet", "deposit-ledger"])
@pytest.mark.parametrize(
    ("allocation_id", "asked", "currency", "released_before"),
    [
        ("owned-by-another-wallet", "5", "FIL", None),
        ("a1", "31", "FIL", None),
        ("a1", "20", "USDC", None),
        ("a1", "20", "FIL", "7"),
    ],
    ids=["another-wallets-allocation", "above-the-held-amount", "another-currency",
         "a-repeat-of-another-amount"],
)
async def test_the_fake_release_refuses_what_the_real_release_refuses(
    fake, allocation_id, asked, currency, released_before,
):
    """The release of wallet main 3b86ebc raises a ValueError, crediting
    nothing, for an allocation this wallet does not own, an amount above the
    held one, another currency, and a repeat of another amount."""
    if fake == "settlement-wallet":
        wallet = _wallet()
        if released_before is not None:
            wallet.allocations["a1"].update(
                released=True, released_amount=Decimal(released_before),
            )
    else:
        wallet = _ledger(a1="30")
        if released_before is not None:
            wallet._released_allocations()["a1"] = (Decimal(released_before), "FIL")
    before = wallet.get_balance("FIL")
    with pytest.raises(ValueError):
        await wallet.release_delegated_allocation(
            allocation_id=allocation_id, amount=Decimal(asked), currency=currency,
        )
    assert wallet.get_balance("FIL") == before


@pytest.mark.asyncio
async def test_the_debtors_release_reads_and_settles_under_the_obligation_key(tmp_path):
    """The status read and the release are keyed by the obligation's
    ``creditor_agent_id``: the creditor wallet's own ``agent_id``. Neither
    the debtor's DID nor the creditor's routing DID (``creditor_did``) is
    the key; with either the read is NotFound and the obligation is held."""
    manager, wallet, delegated = await _held(tmp_path)
    _clocked(manager)
    allocation_id = delegated.allocation.allocation_id
    # The obligation routes to a creditor published under another DID than
    # the wallet key it is owed under.
    routed_as = "did:test:creditor-route"
    manager._agents["Creditor"] = SimpleNamespace(agent_id=routed_as, wallet=wallet)
    manager._agent_names[routed_as] = "Creditor"
    pointer = manager._delegated_obligation_pointer(
        "Debtor", delegated, wallet, amount=Decimal("20"),
    )
    manager._delegated_obligations().record(replace(pointer, creditor_did=routed_as))
    await manager._release_child_budget("Debtor")
    assert wallet.status_calls == [(allocation_id, _CREDITOR)] * 2
    assert wallet.credits == [Decimal("20")]
    assert manager._delegated_obligations().obligations() == []
