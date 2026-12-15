"""Delegated refunds settle only through the creditor wallet's declared guarantee.

#4328 PR-A (rulings rv-4328-3..-6, Nellie's C1..C6): a delegated refund is a
durable host obligation keyed ``(allocation_id, creditor agent_id)``,
committed before the in-memory hold is dropped and before any refund call,
and marked settled only after the creditor wallet's status read confirms the
allocation released with the same amount and currency. A budgeted spawn is
refused by name, before any allocation, unless the parent wallet explicitly
declares that capability with the exact status shape.

Every wallet here is a fake (``tests/utils/settlement_wallet.py``). A test
against a real wallet that declares the capability is owed by #4328 PR-B or
KestrelSovereignAI/kestrel-feature-wallet#16.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kestrel_sovereign import server
from kestrel_sovereign.multi_agent import agent_manager as agent_manager_module
from kestrel_sovereign.multi_agent.agent_manager import AgentManager
from kestrel_sovereign.spawn import delegated_wallet as delegated_wallet_module
from kestrel_sovereign.spawn.delegated_obligations import (
    DEFER_OPERATOR_CONFLICT_HOLD,
    DEFER_REQUIRES_CHILD_FENCING_RELEASE,
    SETTLEMENT_PASS_MIN_INTERVAL,
    SKIPPED_RELEASE_IN_PROGRESS,
    SOURCE_AMOUNT_MISMATCH,
    SOURCE_CALL_RETURNED_STILL_HELD,
    SOURCE_RELEASE_REJECTED,
    SOURCE_STATUS_READ_ERROR,
    STATE_DEFERRED,
    STATE_OPEN,
    DelegatedObligationStore,
    DelegatedRefundHeld,
)
from kestrel_sovereign.spawn.delegated_wallet import (
    DELEGATED_ALLOCATION_STATUS_FIELDS,
    DELEGATED_ALLOCATION_STATUS_KEY,
    REFUSAL_CAPABILITY_MALFORMED,
    REFUSAL_CAPABILITY_NOT_DECLARED,
    REFUSAL_CHILD_SPAWN_RIGHTS,
    REFUSAL_NO_WALLET,
    REFUSAL_PLAIN_DEPOSIT_WALLET,
    REFUSAL_POSTGRESQL_WALLET,
    REFUSAL_STATUS_SHAPE_MISMATCH,
    REFUSAL_WALLET_STORAGE_UNKNOWN,
    BudgetAllocation,
    DelegatedAllocationStatus,
    DelegatedSettlementCapability,
    DelegatedSettlementOutcome,
    DelegatedSettlementRefused,
    DelegatedWallet,
    create_delegated_wallet,
    settle_delegated_allocation,
)
from kestrel_sovereign.spawn.mandate import SpawnMandate
from tests.utils.settlement_wallet import (
    FakeCurrency,
    FencingSettlementWallet,
    PlainWallet,
    SettlementWallet,
    UndeclaredDurableWallet,
    ZeroCloseSettlementWallet,
)

_SQLITE = SimpleNamespace(backend_type="sqlite")
_CREDITOR = "did:test:creditor"


def _mandate(budget="30", depth=0) -> SpawnMandate:
    return SpawnMandate(
        parent_did=_CREDITOR, purpose="settlement", budget_allocation=Decimal(budget),
        ttl_seconds=60, max_child_depth=depth,
    )


def _refusal(wallet, *, storage=_SQLITE, depth=0) -> str:
    # The gate reads the parent's raw storage, not its privacy wrapper.
    parent = SimpleNamespace(agent_id=_CREDITOR, wallet=wallet, _raw_storage=storage)
    with pytest.raises(DelegatedSettlementRefused) as refused:
        AgentManager()._validate_budget_precondition(parent, _mandate(depth=depth))
    return refused.value.reason


async def _held(tmp_path, wallet=None, *, spend="10", budget="30"):
    """A manager holding one real delegated budget from a live creditor."""
    wallet = wallet if wallet is not None else SettlementWallet(agent_id=_CREDITOR, initial_balance=100)
    delegated = await create_delegated_wallet(
        wallet, _CREDITOR, "did:test:debtor", Decimal(budget),
    )
    if Decimal(spend):
        await delegated.transfer(Decimal(spend), "work")
    manager = AgentManager(base_data_dir=tmp_path)
    manager._agents["Creditor"] = SimpleNamespace(
        agent_id=_CREDITOR, wallet=wallet, shutdown=AsyncMock(),
    )
    manager._agent_names[_CREDITOR] = "Creditor"
    manager._child_budgets["Debtor"] = (delegated, wallet)
    return manager, wallet, delegated


def _only_obligation(manager):
    [record] = manager._delegated_obligations().obligations()
    return record


def _deferred(record, reason, source=None):
    """``record`` as a pass would have deferred it (ct-4328-3 (6))."""
    return replace(
        record, state=STATE_DEFERRED, reason=reason, source=source,
        first_deferred_at="2026-12-01T00:00:00+00:00",
    )


def _hold(record, source=SOURCE_AMOUNT_MISMATCH):
    return _deferred(record, DEFER_OPERATOR_CONFLICT_HOLD, source)


def _counts(manager):
    """Per reason and per hold source, from the one reporting read."""
    report = manager.agent_release_health()["delegated_refund_obligations"]
    reasons = {
        reason: entry["count"]
        for reason, entry in report["reasons"].items() if entry["count"]
    }
    sources = {source: count for source, count in report["hold_sources"].items() if count}
    return reasons, sources


# ---------------------------------------------------------------------------
# The capability check: refused by name, before any allocation
# ---------------------------------------------------------------------------


def test_the_declared_capability_names_the_exact_status_shape():
    assert DELEGATED_ALLOCATION_STATUS_KEY == ("allocation_id", "agent_id")
    assert DELEGATED_ALLOCATION_STATUS_FIELDS == (
        "released", "amount", "currency", "durable_child",
    )


@pytest.mark.parametrize(
    ("wallet", "storage", "depth", "reason"),
    [
        (None, _SQLITE, 0, REFUSAL_NO_WALLET),
        (PlainWallet(initial_balance=100), _SQLITE, 0, REFUSAL_PLAIN_DEPOSIT_WALLET),
        (
            UndeclaredDurableWallet(initial_balance=100), _SQLITE, 0,
            REFUSAL_CAPABILITY_NOT_DECLARED,
        ),
        (
            SettlementWallet(agent_id=_CREDITOR, initial_balance=100),
            SimpleNamespace(backend_type="postgres"), 0, REFUSAL_POSTGRESQL_WALLET,
        ),
        (SettlementWallet(agent_id=_CREDITOR, initial_balance=100), None, 0, REFUSAL_WALLET_STORAGE_UNKNOWN),
        (SettlementWallet(agent_id=_CREDITOR, initial_balance=100), _SQLITE, 1, REFUSAL_CHILD_SPAWN_RIGHTS),
    ],
    ids=[
        "absent", "plain-deposit", "release-without-declaration", "postgresql",
        "unknown-storage", "spawn-rights-without-fencing",
    ],
)
def test_a_wallet_that_cannot_settle_is_refused_by_name(wallet, storage, depth, reason):
    assert _refusal(wallet, storage=storage, depth=depth) == reason


#: Declarations whose key or fields are not tuples at all (r7 F3): compared
#: as declared, they are refused by name, never by a ``TypeError``.
_NOT_A_TUPLE_SHAPES = [
    DelegatedSettlementCapability(
        status_key=None, status_fields=DELEGATED_ALLOCATION_STATUS_FIELDS,
    ),
    DelegatedSettlementCapability(
        status_key=DELEGATED_ALLOCATION_STATUS_KEY, status_fields=None,
    ),
    DelegatedSettlementCapability(
        status_key=7, status_fields=DELEGATED_ALLOCATION_STATUS_FIELDS,
    ),
    DelegatedSettlementCapability(
        status_key=list(DELEGATED_ALLOCATION_STATUS_KEY),
        status_fields=DELEGATED_ALLOCATION_STATUS_FIELDS,
    ),
]
_NOT_A_TUPLE_IDS = ["key-none", "fields-none", "key-an-int", "key-a-list"]


@pytest.mark.parametrize(
    "capability",
    [
        DelegatedSettlementCapability(
            status_key=("allocation_id",),
            status_fields=DELEGATED_ALLOCATION_STATUS_FIELDS,
        ),
        DelegatedSettlementCapability(
            status_key=DELEGATED_ALLOCATION_STATUS_KEY,
            status_fields=("released", "amount", "currency"),
        ),
        DelegatedSettlementCapability(
            status_key=DELEGATED_ALLOCATION_STATUS_KEY,
            status_fields=DELEGATED_ALLOCATION_STATUS_FIELDS,
            status_method="allocation_status",
        ),
        *_NOT_A_TUPLE_SHAPES,
    ],
    ids=["other-key", "missing-durable-child", "other-method", *_NOT_A_TUPLE_IDS],
)
def test_a_declared_status_read_without_the_exact_shape_is_refused_by_name(capability):
    class OtherShape(SettlementWallet):
        kestrel_delegated_settlement_capability = capability

    assert _refusal(OtherShape(agent_id=_CREDITOR, initial_balance=100)) == REFUSAL_STATUS_SHAPE_MISMATCH


@pytest.mark.asyncio
@pytest.mark.parametrize("capability", _NOT_A_TUPLE_SHAPES, ids=_NOT_A_TUPLE_IDS)
async def test_a_status_shape_that_is_not_a_tuple_is_held_at_settlement(capability):
    """A declaration whose key or fields cannot even be compared is refused
    by name at settlement as well: a ``status_read_error`` hold with no
    wallet call, never a ``TypeError`` escaping the pass."""

    class NotATuple(SettlementWallet):
        kestrel_delegated_settlement_capability = capability

    wallet = NotATuple(agent_id=_CREDITOR, initial_balance=100)
    wallet.seed_allocation("a1", Decimal("5"))
    settlement = await settle_delegated_allocation(
        wallet, allocation_id="a1", agent_id=_CREDITOR, remaining=Decimal("5"),
        held_amount=Decimal("5"), currency="FIL",
    )
    assert (settlement.outcome, settlement.reason, settlement.source) == (
        DelegatedSettlementOutcome.DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD,
        SOURCE_STATUS_READ_ERROR,
    )
    assert REFUSAL_STATUS_SHAPE_MISMATCH in settlement.detail
    assert wallet.release_calls == []
    assert wallet.status_calls == []


def test_a_declaration_that_is_not_a_capability_is_refused_by_name():
    class Malformed(SettlementWallet):
        kestrel_delegated_settlement_capability = {
            "status_key": DELEGATED_ALLOCATION_STATUS_KEY,
            "status_fields": DELEGATED_ALLOCATION_STATUS_FIELDS,
        }

    assert _refusal(Malformed(agent_id=_CREDITOR, initial_balance=100)) == REFUSAL_CAPABILITY_MALFORMED


def test_a_capability_lent_by_a_proxy_is_not_a_declaration():
    """A wrapper that answers attribute lookups for its wallet (as
    ``DelegatedWallet`` does) cannot lend that wallet's declaration."""

    class Proxy:
        def __init__(self, wallet):
            self._wallet = wallet

        def __getattr__(self, name):
            return getattr(self._wallet, name)

    proxy = Proxy(SettlementWallet(agent_id=_CREDITOR, initial_balance=100))
    assert proxy.kestrel_delegated_settlement_capability is not None
    assert _refusal(proxy) == REFUSAL_PLAIN_DEPOSIT_WALLET


def test_a_declaring_wallet_passes_and_one_covering_fencing_may_grant_spawn_rights():
    parent = SimpleNamespace(
        agent_id=_CREDITOR, wallet=SettlementWallet(agent_id=_CREDITOR, initial_balance=100),
        _raw_storage=_SQLITE,
    )
    AgentManager()._validate_budget_precondition(parent, _mandate())
    fencing = SimpleNamespace(
        agent_id=_CREDITOR, wallet=FencingSettlementWallet(agent_id=_CREDITOR, initial_balance=100),
        _raw_storage=_SQLITE,
    )
    AgentManager()._validate_budget_precondition(fencing, _mandate(depth=1))


def test_the_gate_reads_the_backend_beneath_a_real_privacy_wrapper(tmp_path):
    """A booted agent's ``storage`` is the privacy wrapper, which does not
    answer ``backend_type``: the gate must read the agent's raw storage, or
    it refuses every declaring wallet as ``wallet_storage_unknown``."""
    from kestrel_sovereign.storage.async_storage import AsyncStorage
    from kestrel_sovereign.storage.privacy_wrapper import PrivacyEnforcingStorage

    raw = AsyncStorage(str(tmp_path / "creditor.db"), backend="sqlite")
    wrapped = PrivacyEnforcingStorage(raw)
    assert raw.backend_type == "sqlite"
    assert getattr(wrapped, "backend_type", None) is None
    parent = SimpleNamespace(
        agent_id=_CREDITOR, wallet=SettlementWallet(agent_id=_CREDITOR, initial_balance=100),
        storage=wrapped, _raw_storage=raw,
    )
    AgentManager()._validate_budget_precondition(parent, _mandate())


@pytest.mark.asyncio
async def test_a_budgeted_spawn_is_refused_before_any_allocation(tmp_path):
    """Until a declaring wallet is installed, a budgeted spawn is refused by
    name before admission: no hold, no inception, no operation."""
    wallet = UndeclaredDurableWallet(initial_balance=100)
    wallet.reserve_delegated_allocation = AsyncMock(
        side_effect=AssertionError("no allocation may be taken")
    )
    parent = SimpleNamespace(agent_id=_CREDITOR, wallet=wallet, _raw_storage=_SQLITE)
    manager = AgentManager(base_data_dir=tmp_path)
    manager._agents["Creditor"] = parent
    manager._agent_names[_CREDITOR] = "Creditor"
    manager._admit_agent_operation = AsyncMock(
        side_effect=AssertionError("no spawn may be admitted")
    )
    with pytest.raises(DelegatedSettlementRefused) as refused:
        await manager.spawn_agent("Debtor", parent, _mandate())
    assert refused.value.reason == REFUSAL_CAPABILITY_NOT_DECLARED
    wallet.reserve_delegated_allocation.assert_not_awaited()
    assert wallet.get_balance() == Decimal("100")
    assert manager._child_budgets == {}


# ---------------------------------------------------------------------------
# Settlement: the status read decides (C1c, C1d)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_real_refund_commits_the_pointer_first_and_settles_once(tmp_path):
    """The real ``_release_child_budget_entry``: the pointer is committed,
    with amount and currency, before the creditor wallet is called; the
    status read confirms the release; the obligation is then settled."""
    manager, wallet, delegated = await _held(tmp_path)
    seen_before_release = []
    release = wallet.release_delegated_allocation

    async def observed_release(**kwargs):
        seen_before_release.append(_only_obligation(manager))
        return await release(**kwargs)

    wallet.release_delegated_allocation = observed_release
    await manager._release_child_budget("Debtor")

    [pointer] = seen_before_release
    assert pointer.state == STATE_OPEN
    assert pointer.key == (delegated.allocation.allocation_id, _CREDITOR)
    assert pointer.creditor_did == _CREDITOR
    assert (pointer.amount, pointer.currency) == ("20", "FIL")
    assert wallet.credits == [Decimal("20")]
    assert wallet.get_balance() == Decimal("90")
    assert manager._delegated_obligations().obligations() == []
    assert "Debtor" not in manager._child_budgets
    assert delegated.can_spend(Decimal("1")) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["release", "close_spent"])
async def test_each_settlement_call_is_given_the_wallets_own_currency_key(tmp_path, call):
    """The allocation is reserved under the creditor wallet's own balance key,
    here an ``Enum`` that is not a ``str``; the obligation records only its
    value (``"FIL"``). The real refund names the currency to the release, and
    to the spent-allocation close, by the key the reserve used. (Like
    kestrel-feature-wallet, the fake also accepts the value, so this pins
    which key is sent, not a refusal.)"""
    wallet = ZeroCloseSettlementWallet(
        agent_id=_CREDITOR, initial_balance=100, initial_currency=FakeCurrency.FIL,
    )
    spend = "10" if call == "release" else "30"
    manager, wallet, delegated = await _held(tmp_path, wallet, spend=spend)

    await manager._release_child_budget("Debtor")

    assert wallet.call_currencies == [FakeCurrency.FIL]
    assert manager._delegated_obligations().obligations() == []
    assert "Debtor" not in manager._child_budgets
    if call == "release":
        assert wallet.credits == [Decimal("20")]
        assert wallet.get_balance(FakeCurrency.FIL) == Decimal("90")
    else:
        assert wallet.close_spent_calls == [delegated.allocation.allocation_id]
        assert wallet.get_balance(FakeCurrency.FIL) == Decimal("70")


@pytest.mark.asyncio
@pytest.mark.parametrize("given", ["FIL", FakeCurrency.FIL], ids=["value", "key"])
async def test_the_fake_release_normalizes_the_currency_as_the_feature_wallet_does(given):
    """kestrel-feature-wallet main (3b86ebc) normalizes a release's currency
    through ``Currency(getattr(currency, "value", currency))``; the fake does
    the same onto its own key type, so a value and the key credit alike."""
    wallet = SettlementWallet(
        agent_id=_CREDITOR, initial_balance=100, initial_currency=FakeCurrency.FIL,
    )
    await wallet.reserve_delegated_allocation(
        allocation_id="a1", child_did="did:test:debtor", amount=Decimal("30"),
        memo="hold", currency=FakeCurrency.FIL,
    )
    await wallet.release_delegated_allocation(
        allocation_id="a1", amount=Decimal("20"), currency=given,
    )
    assert wallet.get_balance(FakeCurrency.FIL) == Decimal("90")


@pytest.mark.asyncio
@pytest.mark.parametrize("disagreement", ["amount", "currency"])
async def test_a_release_with_another_amount_or_currency_is_held_as_conflict(
    tmp_path, disagreement
):
    manager, wallet, _delegated = await _held(tmp_path)
    if disagreement == "amount":
        wallet.credit_amount = Decimal("19")
    else:
        release = wallet.release_delegated_allocation

        async def other_currency(**kwargs):
            result = await release(**kwargs)
            for record in wallet.allocations.values():
                record["currency"] = "USDC"
            return result

        wallet.release_delegated_allocation = other_currency
    with pytest.raises(DelegatedRefundHeld) as held:
        await manager._release_child_budget("Debtor")
    assert (held.value.reason, held.value.source) == (
        DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_AMOUNT_MISMATCH,
    )
    record = _only_obligation(manager)
    assert (record.state, record.reason, record.source) == (
        STATE_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_AMOUNT_MISMATCH,
    )
    assert "Debtor" not in manager._child_budgets


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["unknown", "raises", "not-released"])
async def test_a_status_that_is_unknown_or_not_released_is_held_for_the_operator(
    tmp_path, status
):
    manager, wallet, delegated = await _held(tmp_path)
    if status == "unknown":
        wallet.status_override = object()
        expected = SOURCE_STATUS_READ_ERROR
    elif status == "raises":
        # A named wallet#16 error outside (f): a hold, never retried. (An
        # (f)-class error defers instead: test_delegated_settlement_ordering.)
        wallet.ledger_inconsistent = True
        expected = SOURCE_STATUS_READ_ERROR
    else:
        # The release reports success, but the wallet's own record says the
        # allocation was never released: the return value never settles.
        async def claims_success(**kwargs):
            return True

        wallet.release_delegated_allocation = claims_success
        expected = SOURCE_CALL_RETURNED_STILL_HELD
    with pytest.raises(DelegatedRefundHeld) as held:
        await manager._release_child_budget("Debtor")
    assert (held.value.reason, held.value.source) == (DEFER_OPERATOR_CONFLICT_HOLD, expected)
    record = _only_obligation(manager)
    assert (record.state, record.reason, record.source) == (
        STATE_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, expected,
    )
    assert record.amount == "20"
    assert _counts(manager) == ({DEFER_OPERATOR_CONFLICT_HOLD: 1}, {expected: 1})


@pytest.mark.asyncio
async def test_a_value_error_is_held_and_never_retried(tmp_path, caplog):
    manager, wallet, delegated = await _held(tmp_path)
    wallet.release_error = ValueError("allocation amount does not match")
    with caplog.at_level(logging.WARNING, logger=delegated_wallet_module.__name__):
        with pytest.raises(DelegatedRefundHeld) as held:
            await manager._release_child_budget("Debtor")
    assert (held.value.reason, held.value.source) == (
        DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_RELEASE_REJECTED,
    )
    assert len(wallet.release_calls) == 1

    # What the wallet said reaches the operator deciding the hold: logged
    # with its traceback, recorded on the obligation, and reported in
    # health. It is recorded, never parsed: whether the call raised, and
    # the fresh status read, routed it (ct-4328-3 (5)(c)).
    [logged] = [
        record for record in caplog.records
        if record.getMessage().startswith("Delegated allocation")
        and "release_delegated_allocation raised" in record.getMessage()
    ]
    assert logged.exc_info is not None and logged.exc_info[1] is wallet.release_error
    said = "ValueError: allocation amount does not match"
    assert said in _only_obligation(manager).detail
    assert said in str(held.value)
    [reported] = manager.agent_release_health()["delegated_refund_obligations"][
        "obligations"
    ]
    assert said in reported["detail"]

    # Nothing in core retries it: not the hold (dropped), not a later
    # settlement attempt of the same allocation, not the operator retry.
    assert "Debtor" not in manager._child_budgets
    with pytest.raises(DelegatedRefundHeld):
        await manager._release_child_budget_entry(
            "Debtor", delegated=delegated, parent_wallet=wallet,
        )
    assert (await manager.settle_open_delegated_obligations("Creditor")).routed() == []
    assert len(wallet.release_calls) == 1
    assert wallet.credits == []


@pytest.mark.asyncio
async def test_a_durable_child_is_deferred_for_its_fencing_release_and_counted(tmp_path):
    """``durable_child`` routes the refund: no plain release is made; it is
    deferred as ``requires_child_fencing_release``, reported with its count,
    and never retried or re-targeted (PR-B drains it)."""
    manager, wallet, _delegated = await _held(tmp_path)
    wallet.durable_child = True
    await manager._release_child_budget("Debtor")  # deferral is not a failure

    assert wallet.release_calls == []
    record = _only_obligation(manager)
    assert (record.state, record.reason) == (
        STATE_DEFERRED, DEFER_REQUIRES_CHILD_FENCING_RELEASE,
    )
    assert _counts(manager) == ({DEFER_REQUIRES_CHILD_FENCING_RELEASE: 1}, {})
    check = server._agent_release_health_check(manager)
    assert check["status"] == "warn"
    assert check["details"]["delegated_refund_obligations"]["reasons"][
        DEFER_REQUIRES_CHILD_FENCING_RELEASE
    ]["count"] == 1
    # A later pass starts again at the status read and defers again: it
    # never clears by waiting, and no plain release is ever made.
    later = manager._settlement_now() + SETTLEMENT_PASS_MIN_INTERVAL
    manager._settlement_now = lambda: later
    [again] = (await manager.settle_open_delegated_obligations("Creditor")).routed()
    assert again.reason == DEFER_REQUIRES_CHILD_FENCING_RELEASE
    assert wallet.release_calls == []


@pytest.mark.asyncio
async def test_a_runtime_error_without_a_durable_child_is_a_conflict_hold(tmp_path):
    manager, wallet, _delegated = await _held(tmp_path)
    wallet.release_error = RuntimeError(
        "durably provisioned delegated child requires a child-fencing release"
    )
    with pytest.raises(DelegatedRefundHeld) as held:
        await manager._release_child_budget("Debtor")
    # (5)(c): the call raised and the fresh read shows it held with no
    # durable child, whatever the exception's type or message.
    assert (held.value.reason, held.value.source) == (
        DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_RELEASE_REJECTED,
    )
    assert _only_obligation(manager).is_operator_hold
    assert len(wallet.release_calls) == 1


@pytest.mark.asyncio
async def test_a_runtime_error_after_a_confirmed_release_settles(tmp_path):
    """The status read, not the exception, decides: a release that raised
    after crediting is confirmed released and settles once."""
    manager, wallet, _delegated = await _held(tmp_path)
    wallet.release_error = RuntimeError("acknowledgement lost")
    wallet.pay_then_raise = True
    await manager._release_child_budget("Debtor")
    assert wallet.credits == [Decimal("20")]
    assert manager._delegated_obligations().obligations() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["status", "release"])
async def test_cancellation_propagates_and_leaves_the_pointer_open(tmp_path, where):
    manager, wallet, _delegated = await _held(tmp_path)
    if where == "status":
        wallet.status_error = asyncio.CancelledError()
    else:
        wallet.release_error = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await manager._release_child_budget("Debtor")
    record = _only_obligation(manager)
    assert record.state == STATE_OPEN and record.amount == "20"
    # Not held, not dropped: the hold stays for its owner's retry, which
    # asks the wallet's status first.
    assert "Debtor" in manager._child_budgets


@pytest.mark.asyncio
@pytest.mark.parametrize("creditor", ["unpublished", "shutting-down", "storage-let-go"])
async def test_a_refund_is_never_paid_into_a_creditor_that_is_not_live(tmp_path, creditor):
    """No live creditor, no pass: the obligation stays ``open`` with its
    amount (``creditor_unavailable`` is not a reason in ct-4328-3's closed
    set), for a later pass once its creditor is live again. A creditor whose
    shutdown has started is not live either: ``remove_agent`` retains its
    storage handle as that shutdown starts (``_retain_agent_storage``), and
    its wallet is closing. That still holds once its storage has let go and
    before it is unpublished, when the gate no longer reserves its name."""
    manager, wallet, _delegated = await _held(tmp_path)
    if creditor == "unpublished":
        manager._agents.pop("Creditor")
    else:
        stopping = asyncio.get_running_loop().create_future()
        manager._retain_agent_storage(
            "Creditor", manager._agents["Creditor"], shutdown=stopping,
        )
        if creditor == "storage-let-go":
            stopping.set_result(None)
            assert not manager._releases().reserves("Creditor")
        assert "Creditor" in manager._agents
        with pytest.raises(ValueError, match="not live"):
            await manager.settle_open_delegated_obligations("Creditor")
    await manager._release_child_budget("Debtor")
    assert wallet.release_calls == [] and wallet.status_calls == []
    record = _only_obligation(manager)
    assert (record.state, record.reason, record.amount) == (STATE_OPEN, None, "20")
    assert record.last_pass_at is None
    assert "Debtor" not in manager._child_budgets


@pytest.mark.asyncio
async def test_a_ttl_fenced_creditor_is_paid_its_childs_refund_and_can_be_removed(tmp_path):
    """A TTL expiry fences the expiring agent and its whole tree
    (``fence_expired_spawn_routes``) before ``terminate_child`` removes them
    leaf-first. A fenced route is not a shutdown: the mid-tree creditor is
    still published with its wallet open when its budgeted child refunds, so
    the refund is paid into that wallet, as on main, and the creditor's own
    removal that follows is not refused (C2). The operator's pass still
    reaches it too."""
    manager, wallet, delegated = await _held(tmp_path)
    creditor = manager._agents["Creditor"]
    manager.fence_expired_spawn_routes(
        (("Creditor", _CREDITOR), ("Debtor", delegated.allocation.child_did)),
    )
    assert manager._agent_route_is_fenced("Creditor", creditor)

    await manager._release_child_budget("Debtor")

    assert wallet.credits == [Decimal("20")]
    assert manager._delegated_obligations().obligations() == []
    assert "Debtor" not in manager._child_budgets
    manager._refuse_creditor_with_open_obligations("Creditor", _CREDITOR)
    assert not manager._has_budgeted_descendants("Creditor")
    settled = await manager.settle_open_delegated_obligations("Creditor")
    assert settled is not None


# ---------------------------------------------------------------------------
# A crash, then a retry (C6')
# ---------------------------------------------------------------------------


class _Crash(BaseException):
    """The process dying at a chosen point."""


@pytest.mark.asyncio
async def test_a_crash_between_the_pointer_and_the_first_refund_call_retries_once(
    tmp_path, monkeypatch
):
    manager, wallet, _delegated = await _held(tmp_path)

    async def crash(*_args, **_kwargs):
        raise _Crash()

    monkeypatch.setattr(agent_manager_module, "settle_delegated_allocation", crash)
    with pytest.raises(_Crash):
        await manager._release_child_budget("Debtor")
    assert wallet.release_calls == [] and wallet.status_calls == []
    assert _only_obligation(manager).state == STATE_OPEN
    monkeypatch.undo()

    # A restarted host: a new manager over the same durable store, the
    # creditor live again with its wallet; the in-memory hold is gone.
    restarted = AgentManager(base_data_dir=tmp_path)
    restarted._agents["Creditor"] = SimpleNamespace(agent_id=_CREDITOR, wallet=wallet)
    restarted._agent_names[_CREDITOR] = "Creditor"
    [settlement] = (await restarted.settle_open_delegated_obligations("Creditor")).routed()
    assert settlement.outcome == "settled"
    assert wallet.credits == [Decimal("20")]
    assert restarted._delegated_obligations().obligations() == []


@pytest.mark.asyncio
async def test_a_crash_after_the_wallet_credited_retries_without_paying_again(tmp_path):
    manager, wallet, _delegated = await _held(tmp_path)
    wallet.release_error = _Crash()
    wallet.pay_then_raise = True
    with pytest.raises(_Crash):
        await manager._release_child_budget("Debtor")
    assert wallet.credits == [Decimal("20")]
    assert _only_obligation(manager).state == STATE_OPEN

    restarted = AgentManager(base_data_dir=tmp_path)
    restarted._agents["Creditor"] = SimpleNamespace(agent_id=_CREDITOR, wallet=wallet)
    restarted._agent_names[_CREDITOR] = "Creditor"
    wallet.release_error = None
    [settlement] = (await restarted.settle_open_delegated_obligations("Creditor")).routed()
    assert settlement.outcome == "settled"
    assert len(wallet.release_calls) == 1, "the retry called the release again"
    assert wallet.credits == [Decimal("20")], "the retry paid again"
    assert restarted._delegated_obligations().obligations() == []


@pytest.mark.asyncio
async def test_the_retry_never_overtakes_a_release_still_owned_by_the_gate(tmp_path):
    manager, wallet, _delegated = await _held(tmp_path)
    store = manager._delegated_obligations()
    store.record(manager._delegated_obligation_pointer(
        "Debtor", *manager._child_budgets["Debtor"], amount=Decimal("20"),
    ))
    settlement_pass = await manager.settle_open_delegated_obligations("Creditor")
    assert settlement_pass.routed() == []
    assert [result.skipped_because for result in settlement_pass.results] == [
        SKIPPED_RELEASE_IN_PROGRESS,
    ]
    assert wallet.status_calls == [] and wallet.release_calls == []


# ---------------------------------------------------------------------------
# The creditor stays live while it is owed (C2), descendants (C4)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["open", "deferred", "operator_conflict_hold"])
async def test_a_creditor_with_an_open_obligation_is_not_removed(tmp_path, state):
    manager, wallet, delegated = await _held(tmp_path)
    store = manager._delegated_obligations()
    pointer = manager._delegated_obligation_pointer(
        "Debtor", delegated, wallet, amount=Decimal("20"),
    )
    store.record(
        pointer if state == "open"
        else _deferred(pointer, DEFER_REQUIRES_CHILD_FENCING_RELEASE) if state == "deferred"
        else _hold(pointer)
    )
    manager._child_budgets.pop("Debtor")
    with pytest.raises(ValueError, match="unsettled delegated refund"):
        await manager.remove_agent("Creditor")
    assert manager.get_agent("Creditor") is not None
    manager._agents["Creditor"].shutdown.assert_not_awaited()

    # The fleet shutdown's sweep stops it anyway: every agent is stopping, and
    # the obligation stays durable, unchanged, into the next lifespan (#4328).
    creditor = manager._agents["Creditor"]
    owed = store.obligations()
    assert await manager.remove_agent("Creditor", _terminal_fleet_shutdown=True) is True
    creditor.shutdown.assert_awaited()
    assert "Creditor" not in manager._agents
    assert store.obligations() == owed
    assert wallet.release_calls == []


@pytest.mark.asyncio
async def test_a_child_owing_an_obligation_counts_as_a_budgeted_descendant(tmp_path):
    manager, wallet, delegated = await _held(tmp_path)
    manager._parent_children[_CREDITOR] = ["Debtor"]
    manager._child_mandates["Debtor"] = SimpleNamespace(child_did="did:test:debtor")
    store = manager._delegated_obligations()
    store.record(_hold(manager._delegated_obligation_pointer(
        "Debtor", delegated, wallet, amount=Decimal("20"),
    )))
    manager._child_budgets.pop("Debtor")
    assert manager._has_budgeted_descendants("Creditor") is True
    # A stopped descendant owes it durably: the fleet sweep stops its parent.
    assert manager._has_budgeted_descendants(
        "Creditor", terminal_fleet_shutdown=True,
    ) is False

    store.settle(delegated.allocation.allocation_id, _CREDITOR)
    assert manager._has_budgeted_descendants("Creditor") is False


@pytest.mark.asyncio
async def test_an_unresolvable_descendant_counts_as_budgeted(tmp_path):
    manager, _wallet, _delegated = await _held(tmp_path)
    manager._parent_children[_CREDITOR] = ["Unknown"]
    assert manager._has_budgeted_descendants("Creditor") is True


def test_an_unreadable_obligation_store_fails_closed(tmp_path):
    manager = AgentManager(base_data_dir=tmp_path)
    store = manager._delegated_obligations()
    store.path.parent.mkdir(parents=True)
    store.path.write_text("{not json", encoding="utf-8")
    assert manager._has_budgeted_descendants("Anyone") is True
    check = server._agent_release_health_check(manager)
    assert check["status"] == "fail"


def test_the_pointer_is_durable_and_keyed_by_allocation_and_creditor(tmp_path):
    store = DelegatedObligationStore(tmp_path)
    manager = AgentManager(base_data_dir=tmp_path)
    delegated = DelegatedWallet(
        PlainWallet(), BudgetAllocation(child_did="did:c", amount=Decimal("5"), parent_did=_CREDITOR),
    )
    pointer = manager._delegated_obligation_pointer(
        "Debtor", delegated, PlainWallet(), amount=Decimal("5"),
    )
    store.record(pointer)
    store.record(_hold(pointer, SOURCE_RELEASE_REJECTED))
    reread = DelegatedObligationStore(tmp_path)
    [record] = reread.obligations()
    assert record.key == (delegated.allocation.allocation_id, _CREDITOR)
    assert (record.state, record.reason, record.source, record.amount) == (
        STATE_DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_RELEASE_REJECTED, "5",
    )
    assert oct(reread.path.stat().st_mode & 0o777) == "0o600"


# ---------------------------------------------------------------------------
# The settlement function on its own
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_already_released_allocation_settles_without_a_release_call():
    wallet = SettlementWallet(agent_id=_CREDITOR, initial_balance=100)
    wallet.seed_allocation("a1", Decimal("5"))
    wallet.allocations["a1"].update(released=True, released_amount=Decimal("5"))
    settlement = await settle_delegated_allocation(
        wallet, allocation_id="a1", agent_id=_CREDITOR, remaining=Decimal("5"),
        held_amount=Decimal("5"), currency="FIL",
    )
    assert settlement.outcome is DelegatedSettlementOutcome.SETTLED
    assert wallet.release_calls == []


@pytest.mark.asyncio
async def test_a_status_for_another_key_is_unknown():
    wallet = SettlementWallet(agent_id=_CREDITOR, initial_balance=100)
    wallet.status_override = DelegatedAllocationStatus(
        allocation_id="other", agent_id=_CREDITOR, released=True,
        amount=Decimal("5"), currency="FIL", durable_child=False,
    )
    settlement = await settle_delegated_allocation(
        wallet, allocation_id="a1", agent_id=_CREDITOR, remaining=Decimal("5"),
        held_amount=Decimal("5"), currency="FIL",
    )
    assert (settlement.outcome, settlement.reason, settlement.source) == (
        DelegatedSettlementOutcome.DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD,
        SOURCE_STATUS_READ_ERROR,
    )
