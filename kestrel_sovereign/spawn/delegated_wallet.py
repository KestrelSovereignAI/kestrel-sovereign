"""
DelegatedWallet: Budget delegation for spawned child agents.

Wraps a WalletAgent with ceiling enforcement so parent agents can allocate
spending limits to children using a hold/release pattern.

Hold/Release Lifecycle:
1. Parent spawns child with budget=N
2. Parent wallet debited by N (hold)
3. Child's DelegatedWallet ceiling set to N
4. On termination: unspent = N - spent is owed back to the parent and settled
   exactly once by the creditor wallet (pointer in ``delegated_obligations``)
"""

import asyncio
import enum
import hashlib
import inspect
import logging
import sqlite3
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Optional, Protocol

from kestrel_sovereign.spawn.delegated_obligations import (
    DEFER_OPERATOR_CONFLICT_HOLD,
    DEFER_READ_UNAVAILABLE_RETRYING,
    DEFER_REQUIRES_CHILD_FENCING_RELEASE,
    DEFER_REQUIRES_WALLET_ZERO_CLOSE,
    READ_UNAVAILABLE_AFTER_CALL,
    READ_UNAVAILABLE_AT_STATUS,
    SOURCE_ALLOCATION_NOT_FOUND,
    SOURCE_AMOUNT_MISMATCH,
    SOURCE_CALL_RETURNED_STILL_HELD,
    SOURCE_RELEASE_REJECTED,
    SOURCE_STATUS_READ_ERROR,
)

logger = logging.getLogger(__name__)


class WalletProtocol(Protocol):
    """Minimal wallet surface required for delegated budget accounting."""

    _balances: dict

    async def initialize(self) -> None: ...

    def can_afford(self, amount: Decimal, currency: Any) -> bool: ...

    def get_balance(self, currency: Any, balance_type: str = "main") -> Decimal: ...

    async def transfer(
        self, amount: Decimal, memo: str = "", currency: Any = None
    ) -> bool: ...

    async def deposit(
        self,
        amount: Decimal,
        currency: Any = None,
        to_audit: bool = False,
        memo: str = "",
    ) -> bool: ...


class DurableDebitProviderProtocol(Protocol):
    """Provider-owned, durable idempotent debit contract.

    ``prepare_debit_intent`` MUST durably record ``idempotency_key`` before
    any provider debit can occur. ``execute_debit_intent`` may be retried and
    ``resolve_debit_intent`` returns ``True`` (applied), ``False`` (known not
    applied), or ``None`` (still ambiguous).  The allocation keeps only a
    reference to this provider-owned record; an in-memory flag is never used
    as proof that an external debit did or did not happen.
    """

    async def prepare_debit_intent(
        self,
        *,
        idempotency_key: str,
        amount: Decimal,
        memo: str,
        currency: Any,
    ) -> str: ...

    async def execute_debit_intent(self, intent_id: str) -> bool: ...

    async def resolve_debit_intent(self, intent_id: str) -> bool | None: ...


class DurableDelegatedAllocationProviderProtocol(Protocol):
    """Durable parent-side hold/release contract for a delegated budget.

    Child spend intents protect individual work charges.  This separate
    provider contract protects the allocation itself, whose hold and later
    refund can otherwise be ambiguous across a process crash.  Both calls are
    idempotent by ``allocation_id`` and commit their balance mutation with the
    provider's allocation ledger.
    """

    async def reserve_delegated_allocation(
        self,
        *,
        allocation_id: str,
        child_did: str,
        amount: Decimal,
        memo: str,
        currency: Any,
    ) -> bool: ...

    async def release_delegated_allocation(
        self,
        *,
        allocation_id: str,
        amount: Decimal,
        currency: Any,
    ) -> bool: ...


class DurableDelegatedChildWalletProviderProtocol(Protocol):
    """Provider-owned atomic hold plus durable child-wallet provisioning.

    Core cannot infer a feature's storage layout or safely seed private wallet
    state.  Providers that support durable allocations therefore expose this
    optional seam: it commits the parent hold, child initial allocation, and
    replay record together, then returns an initialized child wallet bound to
    durable storage.  ``None`` means the atomic hold was refused for insufficient
    funds; parameter drift and storage failures raise.
    """

    async def reserve_and_provision_delegated_child_wallet(
        self,
        *,
        allocation_id: str,
        child_did: str,
        amount: Decimal,
        memo: str,
        currency: Any,
    ) -> WalletProtocol | None: ...


class DurableDelegatedChildWalletReleaseProviderProtocol(Protocol):
    """Provider-owned terminal release for a durably provisioned child.

    The provider reads its authoritative child balance, fences that child
    against all future debits, credits the parent, and records the terminal
    allocation state in one atomic transaction.  The returned amount is the
    durable release result and is stable across retries; Core must not derive
    it from ``BudgetAllocation.spent``.
    """

    async def release_and_fence_delegated_child_wallet(
        self, *, allocation_id: str, currency: Any
    ) -> Decimal: ...


def _has_direct_callable_contract(wallet: object, name: str) -> bool:
    """Whether ``wallet`` itself declares one callable provider method.

    ``DelegatedWallet`` deliberately proxies ordinary wallet operations through
    ``__getattr__``.  Provider contracts are different: they authorize a
    specific allocation ledger, so discovering one through a wrapper would
    select an ancestor's ledger for a nested, legacy allocation.  Static lookup
    verifies that the immediate object exposes the method before normal binding
    obtains the callable.
    """

    try:
        inspect.getattr_static(wallet, name)
    except AttributeError:
        return False
    return callable(getattr(wallet, name))


def has_durable_delegated_child_wallet_provisioning_contract(wallet: object) -> bool:
    """Whether *wallet* atomically reserves and provisions a durable child.

    This capability is the authority for a production spawn's affordability
    decision.  It is intentionally shared with ``AgentManager`` so a stale
    synchronous cache check cannot be reintroduced before the provider's
    idempotent reserve.
    """

    return _has_direct_callable_contract(
        wallet, "reserve_and_provision_delegated_child_wallet"
    )


# ----------------------------------------------------------------------
# Declared delegated settlement (#4328: rv-4328-4..-6, ct-4328-3 Part C,
# rv-4328-17).
#
# Exactly-once settlement of a delegated refund is the creditor wallet's own
# guarantee: it credits and marks the allocation ``released`` in one
# transaction keyed by the allocation. Core never infers that guarantee from
# method names. A wallet states it by declaring a
# :class:`DelegatedSettlementCapability` under
# ``DELEGATED_SETTLEMENT_CAPABILITY_ATTRIBUTE`` on the wallet object itself
# (a proxy such as ``DelegatedWallet`` cannot lend an ancestor's), naming the
# exact status shape its read returns and the class its read raises for an
# allocation it does not have. Core settles only on that read.
# ----------------------------------------------------------------------

#: The attribute a wallet declares its settlement capability under.
DELEGATED_SETTLEMENT_CAPABILITY_ATTRIBUTE = "kestrel_delegated_settlement_capability"
#: The key and fields of the status read, exactly, in this order.
DELEGATED_ALLOCATION_STATUS_KEY: tuple[str, ...] = ("allocation_id", "agent_id")
DELEGATED_ALLOCATION_STATUS_FIELDS: tuple[str, ...] = (
    "released", "amount", "currency", "durable_child",
)
#: The wallet method that reads one allocation's status.
DELEGATED_ALLOCATION_STATUS_METHOD = "delegated_allocation_status"
#: The wallet method that closes a fully spent allocation with no durable
#: child wallet (kestrel-feature-wallet#16 item 3). Core calls it only when
#: the capability declares ``close_spent_allocation``.
CLOSE_SPENT_DELEGATED_ALLOCATION_METHOD = "close_spent_delegated_allocation"
#: Declared NotFound classes that would match too much (rv-4328-17 (b)).
_TOO_BROAD_NOT_FOUND: tuple[type, ...] = (ValueError, Exception, BaseException)


@dataclass(frozen=True)
class DelegatedAllocationStatus:
    """One delegated allocation as the creditor wallet records it.

    Keyed ``(allocation_id, agent_id)``, where ``agent_id`` is the creditor's
    DID. ``released`` is True once the wallet has credited the allocation back
    in the same transaction that marked it released; ``amount`` and
    ``currency`` are what that release credited. ``durable_child`` is True when
    the allocation provisioned a durable child wallet, whose release must also
    fence the child (``release_and_fence_delegated_child_wallet``).
    """

    allocation_id: str
    agent_id: str
    released: bool
    amount: Decimal
    currency: str
    durable_child: bool


@dataclass(frozen=True)
class DelegatedSettlementCapability:
    """What a wallet explicitly declares about delegated settlement.

    ``status_key`` and ``status_fields`` must name
    ``DELEGATED_ALLOCATION_STATUS_KEY`` and ``DELEGATED_ALLOCATION_STATUS_FIELDS``
    exactly: a declaration naming another shape is refused by name.

    ``status_not_found_error`` is the class, as a class object, the status
    read raises for an allocation the wallet does not have (rv-4328-17).
    Core classifies a status-read error with ``isinstance`` against it,
    first, and never by name or message. It must be a subclass of
    ``Exception`` other than ``ValueError``, ``Exception`` or
    ``BaseException`` themselves.

    ``child_fencing_release`` declares that the wallet's
    ``release_and_fence_delegated_child_wallet`` settles a durable child.
    ``close_spent_allocation`` declares that its
    ``close_spent_delegated_allocation`` closes a fully spent allocation:
    without it, core never closes one (it defers ``requires_wallet_zero_close``).
    """

    status_key: tuple[str, ...]
    status_fields: tuple[str, ...]
    status_method: str = DELEGATED_ALLOCATION_STATUS_METHOD
    status_not_found_error: Optional[type] = None
    child_fencing_release: bool = False
    close_spent_allocation: bool = False


#: Why a wallet cannot back a budgeted spawn. Every refusal names one.
REFUSAL_NO_WALLET = "no_wallet"
REFUSAL_PLAIN_DEPOSIT_WALLET = "plain_deposit_wallet"
REFUSAL_POSTGRESQL_WALLET = "postgresql_wallet_unsupported"
REFUSAL_WALLET_STORAGE_UNKNOWN = "wallet_storage_unknown"
REFUSAL_CAPABILITY_NOT_DECLARED = "settlement_capability_not_declared"
REFUSAL_CAPABILITY_MALFORMED = "settlement_capability_malformed"
REFUSAL_STATUS_SHAPE_MISMATCH = "settlement_status_shape_mismatch"
REFUSAL_NOT_FOUND_CLASS_MISSING = "settlement_not_found_class_missing"
REFUSAL_NOT_FOUND_CLASS_INVALID = "settlement_not_found_class_invalid"
REFUSAL_NOT_FOUND_CLASS_TOO_BROAD = "settlement_not_found_class_too_broad"
REFUSAL_CLOSE_SPENT_CONTRACT_MISSING = "settlement_close_spent_contract_missing"
REFUSAL_RELEASE_CONTRACT_MISSING = "settlement_release_contract_missing"
REFUSAL_DURABLE_CHILD_PROVISIONING = "durable_child_provisioning_not_yet_settled"
REFUSAL_CHILD_SPAWN_RIGHTS = "child_spawn_rights_require_child_fencing_release"
REFUSAL_NESTED_DELEGATED_WALLET = "nested_delegated_budget_not_yet_settled"
#: A standalone root's spawn tree has no host surface for its refund
#: obligations yet (rv-4328-18 Q1; lifted by #4413).
REFUSAL_STANDALONE_BUDGETED_SPAWN = "standalone_budgeted_spawn_unsupported"


class DelegatedSettlementRefused(ValueError):
    """A budgeted spawn refused before any allocation, with a named reason."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"Spawn refused ({reason}): {detail}")
        self.reason = reason


def _durable_allocation_methods(wallet: object) -> bool:
    return any(
        _has_direct_callable_contract(wallet, name)
        for name in (
            "reserve_delegated_allocation",
            "release_delegated_allocation",
            DELEGATED_ALLOCATION_STATUS_METHOD,
        )
    )


def _validate_declared_capability(
    wallet: object, declared: object,
) -> DelegatedSettlementCapability:
    """Return ``declared`` if it is a complete capability for ``wallet``.

    Refused by name: not a ``DelegatedSettlementCapability``; another status
    shape, or a status read the wallet does not have; a NotFound class that
    is missing, not an ``Exception`` class, or too broad (rv-4328-17 (b)); a
    declared spent-allocation close the wallet does not have; and a wallet
    without the durable release it settles through. Nothing here has a side
    effect. A spawn also needs the durable reserve
    (``require_delegated_settlement_capability``); settlement does not.
    """
    if not isinstance(declared, DelegatedSettlementCapability):
        raise DelegatedSettlementRefused(
            REFUSAL_CAPABILITY_MALFORMED,
            "the parent wallet's declared settlement capability is not a "
            "DelegatedSettlementCapability.",
        )
    # Compared as declared, never converted: ``tuple(None)`` would raise a
    # ``TypeError`` instead of this named refusal.
    if (
        type(declared.status_key) is not tuple
        or type(declared.status_fields) is not tuple
        or declared.status_key != DELEGATED_ALLOCATION_STATUS_KEY
        or declared.status_fields != DELEGATED_ALLOCATION_STATUS_FIELDS
        or declared.status_method != DELEGATED_ALLOCATION_STATUS_METHOD
        or not _has_direct_callable_contract(wallet, declared.status_method)
    ):
        raise DelegatedSettlementRefused(
            REFUSAL_STATUS_SHAPE_MISMATCH,
            "the parent wallet's declared status read must be "
            f"{DELEGATED_ALLOCATION_STATUS_METHOD} keyed "
            f"{DELEGATED_ALLOCATION_STATUS_KEY} returning "
            f"{DELEGATED_ALLOCATION_STATUS_FIELDS}.",
        )
    not_found = declared.status_not_found_error
    if not_found is None:
        raise DelegatedSettlementRefused(
            REFUSAL_NOT_FOUND_CLASS_MISSING,
            "the parent wallet's declared status read does not name the class "
            "it raises for an allocation it does not have "
            "(status_not_found_error; KestrelSovereignAI/kestrel-feature-wallet#16).",
        )
    if any(not_found is broad for broad in _TOO_BROAD_NOT_FOUND):
        raise DelegatedSettlementRefused(
            REFUSAL_NOT_FOUND_CLASS_TOO_BROAD,
            f"the parent wallet's declared NotFound class {not_found!r} would "
            "classify every status-read error as a missing allocation.",
        )
    if not (isinstance(not_found, type) and issubclass(not_found, Exception)):
        raise DelegatedSettlementRefused(
            REFUSAL_NOT_FOUND_CLASS_INVALID,
            f"the parent wallet's declared NotFound class {not_found!r} is not "
            "a subclass of Exception.",
        )
    if type(declared.close_spent_allocation) is not bool or type(
        declared.child_fencing_release
    ) is not bool:
        raise DelegatedSettlementRefused(
            REFUSAL_CAPABILITY_MALFORMED,
            "the parent wallet's declared release flags must be booleans.",
        )
    if declared.close_spent_allocation and not _has_direct_callable_contract(
        wallet, CLOSE_SPENT_DELEGATED_ALLOCATION_METHOD
    ):
        raise DelegatedSettlementRefused(
            REFUSAL_CLOSE_SPENT_CONTRACT_MISSING,
            "the parent wallet declares close_spent_allocation but has no "
            f"{CLOSE_SPENT_DELEGATED_ALLOCATION_METHOD}.",
        )
    if not _has_direct_callable_contract(wallet, "release_delegated_allocation"):
        raise DelegatedSettlementRefused(
            REFUSAL_RELEASE_CONTRACT_MISSING,
            "the parent wallet declares settlement but lacks the durable "
            "release_delegated_allocation it settles through.",
        )
    return declared


def require_delegated_settlement_capability(
    wallet: object, *, storage_backend: Optional[str],
) -> DelegatedSettlementCapability:
    """Return ``wallet``'s declared settlement capability, or refuse by name.

    Refused: no wallet; a wallet on PostgreSQL, or on storage it cannot
    name; a plain-deposit wallet; a wallet whose durable allocation methods
    are present but that declares no capability (a structural match is not a
    declaration); and every incomplete declaration
    (``_validate_declared_capability``).
    """
    if wallet is None:
        raise DelegatedSettlementRefused(
            REFUSAL_NO_WALLET,
            "a per-child budget requires the parent to have a funded wallet "
            "(enable the wallet feature). Spawn without a budget or fund the "
            "parent's wallet.",
        )
    if isinstance(wallet, DelegatedWallet):
        raise DelegatedSettlementRefused(
            REFUSAL_NESTED_DELEGATED_WALLET,
            "a budgeted parent's own delegated wallet cannot yet settle a "
            "grandchild's refund (#4328 PR-B).",
        )
    if storage_backend == "postgres":
        raise DelegatedSettlementRefused(
            REFUSAL_POSTGRESQL_WALLET,
            "delegated budgets are not yet settled on a PostgreSQL wallet "
            "(KestrelSovereignAI/kestrel-feature-wallet#17).",
        )
    if storage_backend != "sqlite":
        raise DelegatedSettlementRefused(
            REFUSAL_WALLET_STORAGE_UNKNOWN,
            f"the parent wallet's storage ({storage_backend!r}) cannot be "
            "confirmed to settle a delegated refund exactly once.",
        )
    try:
        declared = inspect.getattr_static(
            wallet, DELEGATED_SETTLEMENT_CAPABILITY_ATTRIBUTE
        )
    except AttributeError:
        if _durable_allocation_methods(wallet):
            raise DelegatedSettlementRefused(
                REFUSAL_CAPABILITY_NOT_DECLARED,
                "the parent wallet has delegated allocation methods but does "
                "not declare the delegated settlement capability; methods "
                "alone are not a guarantee "
                "(KestrelSovereignAI/kestrel-feature-wallet#16).",
            ) from None
        raise DelegatedSettlementRefused(
            REFUSAL_PLAIN_DEPOSIT_WALLET,
            "the parent wallet only takes plain deposits, which cannot settle "
            "a delegated refund exactly once.",
        ) from None
    capability = _validate_declared_capability(wallet, declared)
    if not _has_direct_callable_contract(wallet, "reserve_delegated_allocation"):
        raise DelegatedSettlementRefused(
            REFUSAL_RELEASE_CONTRACT_MISSING,
            "the parent wallet declares settlement but lacks the durable "
            "reserve_delegated_allocation that takes the hold.",
        )
    return capability


def refuse_unsettled_delegated_spawn(
    wallet: object,
    capability: DelegatedSettlementCapability,
    *, child_spawn_rights: bool,
) -> None:
    """Refuse, by name, a budgeted spawn PR-A of #4328 cannot settle.

    A wallet that would provision a durable child through
    ``reserve_and_provision_delegated_child_wallet`` settles only through the
    child-fencing release, which is not yet settled as an obligation. A child
    that would hold spawn rights needs the declared capability to cover that
    child-fencing release too (rv-4328-5 (3)).
    """
    if has_durable_delegated_child_wallet_provisioning_contract(wallet):
        raise DelegatedSettlementRefused(
            REFUSAL_DURABLE_CHILD_PROVISIONING,
            "the parent wallet would provision a durable child through "
            "reserve_and_provision_delegated_child_wallet, whose settlement "
            "is not yet supported (#4328 PR-B).",
        )
    if child_spawn_rights and not (
        capability.child_fencing_release
        and _has_direct_callable_contract(
            wallet, "release_and_fence_delegated_child_wallet"
        )
    ):
        raise DelegatedSettlementRefused(
            REFUSAL_CHILD_SPAWN_RIGHTS,
            "a budgeted child with spawn rights (max_child_depth > 0) "
            "requires the parent wallet's declared settlement capability to "
            "cover release_and_fence_delegated_child_wallet.",
        )


# ----------------------------------------------------------------------
# The core ordering rule (ct-4328-3 Part C (1)-(5)) for one obligation in
# one settlement pass.
# ----------------------------------------------------------------------


class DelegatedSettlementOutcome(enum.Enum):
    """How one obligation ended one settlement pass."""

    #: The wallet's status confirms the release: the obligation is settled.
    SETTLED = "settled"
    #: Not settled; ``reason`` is one of ``DEFERRAL_REASONS``.
    DEFERRED = "deferred"


@dataclass(frozen=True)
class DelegatedSettlement:
    """One obligation's route through one settlement pass.

    ``reason`` and ``source`` are from the closed sets in
    ``delegated_obligations``. ``read_made`` says whether a status read
    returned or raised; ``read_unavailable_at`` names where an (f) failure
    happened (at (1), or at (5)'s fresh read).
    """

    outcome: DelegatedSettlementOutcome
    reason: Optional[str] = None
    source: Optional[str] = None
    status: Optional[DelegatedAllocationStatus] = None
    detail: str = ""
    read_made: bool = False
    read_unavailable_at: Optional[str] = None


def is_read_unavailable_error(error: BaseException) -> bool:
    """(5)(f): a status read that could not be made, but may be made later.

    ``sqlite3.OperationalError`` whose base code (``sqlite_errorcode & 0xFF``)
    is ``SQLITE_BUSY`` or ``SQLITE_LOCKED``; ``OSError``; or a timeout
    acquiring the wallet's balance lock, which is a ``TimeoutError`` and so an
    ``OSError``. A runtime whose error carries no ``sqlite_errorcode`` is not
    (f): it fails closed, never by reading the message text.
    """
    if isinstance(error, sqlite3.OperationalError):
        code = getattr(error, "sqlite_errorcode", None)
        return type(code) is int and (code & 0xFF) in (
            sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED,
        )
    return isinstance(error, OSError)


def classify_status_read_error(
    error: Exception, not_found: type,
) -> tuple[str, Optional[str]]:
    """Route a status-read error to ``(reason, source)`` (ct-4328-3 (1), (5)(e)/(f)).

    The wallet's declared NotFound class is tested first, by ``isinstance``
    (rv-4328-17). Then (f) defers ``read_unavailable_retrying``. Anything
    else, a named wallet error or not, is operator_conflict_hold
    (``status_read_error``).
    """

    if isinstance(error, not_found):
        return DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_ALLOCATION_NOT_FOUND
    if is_read_unavailable_error(error):
        return DEFER_READ_UNAVAILABLE_RETRYING, None
    return DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_ERROR


def _sqlite_error_code(error: BaseException) -> Optional[int]:
    code = getattr(error, "sqlite_errorcode", None)
    return code if type(code) is int else None


def _status_amount(status: DelegatedAllocationStatus) -> Optional[Decimal]:
    try:
        amount = Decimal(status.amount)
    except (TypeError, ValueError, InvalidOperation):
        return None
    return amount if amount.is_finite() else None


@dataclass(frozen=True)
class _StatusRead:
    status: Optional[DelegatedAllocationStatus]
    reason: Optional[str] = None
    source: Optional[str] = None
    unavailable: bool = False
    detail: str = ""


async def _read_status(
    wallet: object, capability: DelegatedSettlementCapability, *,
    allocation_id: str, agent_id: str,
) -> _StatusRead:
    """One item-2 status read, made outside any release call.

    Returns the status, or the route its failure takes. A record that is not
    a ``DelegatedAllocationStatus`` for this key, with boolean flags and a
    finite amount, is a ``status_read_error``. Cancellation, other
    ``BaseException``s and execution-control errors propagate.
    """
    from kestrel_sovereign.execution_custody import is_execution_control_error

    read = getattr(wallet, capability.status_method)
    try:
        status = await read(allocation_id=allocation_id, agent_id=agent_id)
    except Exception as error:  # noqa: BLE001 - classified by declared type below
        if is_execution_control_error(error):
            raise
        reason, source = classify_status_read_error(
            error, capability.status_not_found_error,
        )
        # Logged for diagnosis (C-1); the declared type routed it, never the text.
        logger.warning(
            "Delegated allocation %s status read for creditor %s raised %s "
            "(sqlite_errorcode=%s): routed %s%s",
            allocation_id, agent_id, type(error).__qualname__,
            _sqlite_error_code(error), reason, f" ({source})" if source else "",
            exc_info=(type(error), error, error.__traceback__),
        )
        return _StatusRead(
            None, reason, source, unavailable=source is None,
            detail=f"the status read raised {type(error).__name__}: {error}",
        )
    if (
        not isinstance(status, DelegatedAllocationStatus)
        or status.allocation_id != allocation_id
        or status.agent_id != agent_id
        or type(status.released) is not bool
        or type(status.durable_child) is not bool
        or _status_amount(status) is None
    ):
        return _StatusRead(
            None, DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_ERROR,
            detail=f"the status read returned a malformed record: {status!r}",
        )
    return _StatusRead(status)


def _route_released(
    status: DelegatedAllocationStatus, *, remaining: Decimal,
    held_amount: Decimal, currency: Any, when: str,
) -> DelegatedSettlement:
    """(2): a released allocation; no release method is called.

    (2a) ``durable_child``: settled on the recorded amount, the child's
    unspent balance at fence time, with no comparison to ``remaining``; a
    conflict only if it exceeds the held amount or the currency differs.
    (2b) otherwise: the recorded amount and currency must equal the
    obligation's. Either mismatch is operator_conflict_hold
    (``amount_mismatch``).
    """

    released = _status_amount(status)
    same_currency = _currency_value(status.currency) == _currency_value(currency)
    if status.durable_child:
        matches = same_currency and Decimal(0) <= released <= held_amount
        expected = f"at most {held_amount} {_currency_value(currency)}"
    else:
        matches = same_currency and released == remaining
        expected = f"{remaining} {_currency_value(currency)}"
    if matches:
        return DelegatedSettlement(
            DelegatedSettlementOutcome.SETTLED, status=status, read_made=True,
        )
    return DelegatedSettlement(
        DelegatedSettlementOutcome.DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD,
        SOURCE_AMOUNT_MISMATCH, status,
        detail=(
            f"{when}: the wallet released {status.amount} {status.currency}, "
            f"expected {expected}"
        ),
        read_made=True,
    )


def settlement_capability_of(wallet: object) -> DelegatedSettlementCapability:
    """``wallet``'s complete declared capability, or ``DelegatedSettlementRefused``."""
    try:
        declared = inspect.getattr_static(
            wallet, DELEGATED_SETTLEMENT_CAPABILITY_ATTRIBUTE
        )
    except AttributeError:
        raise DelegatedSettlementRefused(
            REFUSAL_CAPABILITY_NOT_DECLARED,
            "the creditor wallet no longer declares the settlement capability.",
        ) from None
    return _validate_declared_capability(wallet, declared)


async def settle_delegated_allocation(
    wallet: object,
    *,
    allocation_id: str,
    agent_id: str,
    remaining: Decimal,
    held_amount: Decimal,
    currency: Any,
) -> DelegatedSettlement:
    """Route one obligation through one settlement pass (ct-4328-3 Part C).

    ``remaining`` is the refund the obligation records; ``held_amount`` the
    allocation's held amount. In this order:

    (1) the wallet's status read, outside any release call. Its error goes
        to the declared NotFound class first (``allocation_not_found``),
        then (f) (``read_unavailable_retrying``), else ``status_read_error``;
        no release call follows a status-read error.
    (2) released: no release method is called; settled or ``amount_mismatch``.
    (3) held with ``durable_child``: deferred ``requires_child_fencing_release``.
    (4) held otherwise: nothing remaining calls
        ``close_spent_delegated_allocation`` only when its capability is
        declared, else defers ``requires_wallet_zero_close`` (never a zero
        plain release); something remaining calls
        ``release_delegated_allocation(amount=remaining)``.
    (5) at most that one mutating call. Then exactly one fresh status read,
        routed on that read and whether the call raised, never on its return
        value, exception type or message: released goes through (2);
        raised with a durable child, ``requires_child_fencing_release``;
        raised otherwise, ``release_rejected``; returned and still held,
        ``call_returned_still_held``; a read error as in (1).

    The (f) bound is applied by the caller, which holds the obligation's
    durable streak (``delegated_obligations.deferred_after_pass``).
    Cancellation propagates, and so does an execution-control error (an
    uncertain native commit): the pass is then not complete, and the
    obligation stays as it was for a later pass that reads status first.
    """
    from kestrel_sovereign.execution_custody import is_execution_control_error

    remaining = Decimal(remaining)
    held_amount = Decimal(held_amount)
    if not remaining.is_finite() or remaining < 0:
        raise ValueError(f"a delegated refund of {remaining} cannot be settled")
    try:
        capability = settlement_capability_of(wallet)
    except DelegatedSettlementRefused as refused:
        # Without a complete declaration there is no status read to make.
        return DelegatedSettlement(
            DelegatedSettlementOutcome.DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD,
            SOURCE_STATUS_READ_ERROR,
            detail=f"the creditor wallet's status read cannot be made ({refused.reason})",
        )
    key = {"allocation_id": allocation_id, "agent_id": agent_id}

    # (1) The status read.
    first = await _read_status(wallet, capability, **key)
    if first.status is None:
        return DelegatedSettlement(
            DelegatedSettlementOutcome.DEFERRED, first.reason, first.source,
            detail=first.detail, read_made=True,
            read_unavailable_at=READ_UNAVAILABLE_AT_STATUS if first.unavailable else None,
        )
    status = first.status
    # (2) Released: no release method is called.
    if status.released:
        return _route_released(
            status, remaining=remaining, held_amount=held_amount,
            currency=currency, when="already released",
        )
    # (3) Held with a durable child: only the fencing release settles it.
    if status.durable_child:
        return DelegatedSettlement(
            DelegatedSettlementOutcome.DEFERRED, DEFER_REQUIRES_CHILD_FENCING_RELEASE,
            status=status, read_made=True,
            detail="the allocation provisioned a durable child; only its fencing release settles it",
        )
    # (4) Held, no durable child: the one mutating call of this pass. The
    # obligation records the currency as its value; the call names it by the
    # key the reserve used.
    currency = _wallet_currency_key(wallet, currency)
    if remaining == 0:
        if not capability.close_spent_allocation:
            return DelegatedSettlement(
                DelegatedSettlementOutcome.DEFERRED, DEFER_REQUIRES_WALLET_ZERO_CLOSE,
                status=status, read_made=True,
                detail=(
                    "nothing remains and the creditor wallet declares no "
                    f"{CLOSE_SPENT_DELEGATED_ALLOCATION_METHOD}"
                ),
            )
        call = CLOSE_SPENT_DELEGATED_ALLOCATION_METHOD
        arguments = {"allocation_id": allocation_id, "currency": currency}
    else:
        call = "release_delegated_allocation"
        arguments = {
            "allocation_id": allocation_id, "amount": remaining, "currency": currency,
        }
    raised: Optional[Exception] = None
    try:
        await getattr(wallet, call)(**arguments)
    except Exception as error:  # noqa: BLE001 - only whether it raised routes
        if is_execution_control_error(error):
            raise
        raised = error
    # (5) Exactly one fresh status read; route on it and on ``raised`` alone.
    after = await _read_status(wallet, capability, **key)
    if after.status is None:
        settlement = DelegatedSettlement(
            DelegatedSettlementOutcome.DEFERRED, after.reason, after.source,
            detail=after.detail, read_made=True,
            read_unavailable_at=READ_UNAVAILABLE_AFTER_CALL if after.unavailable else None,
        )
    elif after.status.released:
        settlement = _route_released(
            after.status, remaining=remaining, held_amount=held_amount,
            currency=currency, when=f"after {call}",
        )
    elif raised is not None and after.status.durable_child:
        # (5)(b): PR-A's call was a plain release or close, the wrong path.
        settlement = DelegatedSettlement(
            DelegatedSettlementOutcome.DEFERRED, DEFER_REQUIRES_CHILD_FENCING_RELEASE,
            status=after.status, read_made=True,
            detail=f"{call} raised and the allocation has a durable child",
        )
    elif raised is not None:
        settlement = DelegatedSettlement(
            DelegatedSettlementOutcome.DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD,
            SOURCE_RELEASE_REJECTED, after.status, read_made=True,
            detail=f"{call} raised and the allocation is still held",
        )
    else:
        settlement = DelegatedSettlement(
            DelegatedSettlementOutcome.DEFERRED, DEFER_OPERATOR_CONFLICT_HOLD,
            SOURCE_CALL_RETURNED_STILL_HELD, after.status, read_made=True,
            detail=f"{call} returned and the allocation is still held",
        )
    if raised is not None:
        # Logged and recorded for diagnosis (C-1, N6c); never routed on.
        logger.warning(
            "Delegated allocation %s owed to %s: %s raised %s "
            "(sqlite_errorcode=%s); the fresh status read routed it %s%s",
            allocation_id, agent_id, call, type(raised).__qualname__,
            _sqlite_error_code(raised), settlement.reason or settlement.outcome.value,
            f" ({settlement.source})" if settlement.source else "",
            exc_info=(type(raised), raised, raised.__traceback__),
        )
        settlement = replace(
            settlement,
            detail=f"{settlement.detail}; the wallet said {type(raised).__name__}: {raised}",
        )
    return settlement


class BudgetExceededError(Exception):
    """Raised when a transaction would exceed the delegated budget ceiling."""


class DelegatedSpendOutcomeUnknown(RuntimeError):
    """A provider debit may have applied and must be reconciled before refund."""


@dataclass(frozen=True)
class DelegatedSpendIntent:
    """Serializable reference to a provider-owned durable debit intent."""

    intent_id: str
    idempotency_key: str
    amount: Decimal
    currency: str
    created_at: str


@dataclass
class BudgetAllocation:
    """Tracks a budget delegation from parent to child agent."""

    child_did: str
    amount: Decimal
    spent: Decimal = Decimal("0")
    parent_did: str = ""
    allocation_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    next_spend_sequence: int = 0
    # This is a reconciliation reference, not the source of durability.  The
    # provider contract above owns the durable debit intent and outcome.
    pending_spend_intent: DelegatedSpendIntent | None = None
    # ``True`` means the parent hold is provider-owned and its refund must use
    # the same durable allocation record rather than an ordinary deposit.
    parent_hold_durable: bool = False
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def remaining(self) -> Decimal:
        """Budget remaining before ceiling is hit."""
        return self.amount - self.spent

    @property
    def is_exhausted(self) -> bool:
        """True if no budget remains."""
        return self.spent >= self.amount


class DelegatedWallet:
    """Wallet wrapper that enforces a spending ceiling from a parent allocation.

    Every transaction is checked against the ceiling: ``spent + cost <= amount``.
    Overspend attempts raise ``BudgetExceededError``.
    """

    def __init__(
        self,
        wallet: WalletProtocol,
        allocation: BudgetAllocation,
    ):
        self._wallet = wallet
        self.allocation = allocation
        self.transactions: list[dict] = []
        # Removal can quarantine cancellation-resistant cognition and refund
        # this child's allocation before that cognition finishes.  The reaper
        # must not be able to spend funds after they return to the parent.
        self._revoked = False
        self._spend_lock = asyncio.Lock()
        # A refund may await arbitrary parent-wallet I/O. Record its attempt
        # under the same lock so a cancelled/ambiguous deposit is never blindly
        # replayed and credited twice.
        self._refund_attempted = False
        self._refund_completed = False

    def _durable_debit_provider(self) -> DurableDebitProviderProtocol:
        provider = self._wallet
        required = (
            "prepare_debit_intent",
            "execute_debit_intent",
            "resolve_debit_intent",
        )
        if not all(_has_direct_callable_contract(provider, name) for name in required):
            raise RuntimeError(
                "delegated child spending requires a provider-owned durable "
                "idempotent debit intent contract"
            )
        return provider  # type: ignore[return-value]

    @staticmethod
    def _durable_allocation_provider(
        wallet: WalletProtocol,
    ) -> DurableDelegatedAllocationProviderProtocol | None:
        required = (
            "reserve_delegated_allocation",
            "release_delegated_allocation",
        )
        if all(_has_direct_callable_contract(wallet, name) for name in required):
            return wallet  # type: ignore[return-value]
        return None

    @staticmethod
    def _durable_child_wallet_provider(
        wallet: WalletProtocol,
    ) -> DurableDelegatedChildWalletProviderProtocol | None:
        if has_durable_delegated_child_wallet_provisioning_contract(wallet):
            return wallet  # type: ignore[return-value]
        return None

    @staticmethod
    def _durable_child_wallet_release_provider(
        wallet: WalletProtocol,
    ) -> DurableDelegatedChildWalletReleaseProviderProtocol | None:
        if _has_direct_callable_contract(
            wallet, "release_and_fence_delegated_child_wallet"
        ):
            return wallet  # type: ignore[return-value]
        return None

    async def _reconcile_pending_spend(self) -> None:
        """Resolve any provider debit before another debit or a refund."""

        intent = self.allocation.pending_spend_intent
        if intent is None:
            return
        provider = self._durable_debit_provider()
        outcome = await provider.resolve_debit_intent(intent.intent_id)
        if outcome is None:
            raise DelegatedSpendOutcomeUnknown(
                "delegated child debit outcome is ambiguous; refusing refund or new spend"
            )
        if outcome is True:
            self.allocation.spent += intent.amount
            self._record_spend(intent.amount, intent.currency, "reconciled durable debit")
        self.allocation.pending_spend_intent = None

    def fence_spending(self) -> None:
        """Immediately refuse new spends without waiting for wallet I/O.

        A spend already holding ``_spend_lock`` may still be inside the wrapped
        wallet transfer.  The eventual refund waits for that exact transfer,
        so it snapshots the final amount and cannot refund before a late debit.
        This synchronous fence lets a bounded control-plane removal hand the
        remaining wait to a retained cleanup owner instead of blocking forever.
        """

        self._revoked = True

    @property
    def ceiling(self) -> Decimal:
        """The maximum amount this wallet is allowed to spend."""
        return self.allocation.amount

    @property
    def spent(self) -> Decimal:
        """Total amount spent so far."""
        return self.allocation.spent

    @property
    def remaining(self) -> Decimal:
        """Budget remaining."""
        return self.allocation.remaining

    def can_spend(self, cost: Decimal) -> bool:
        """Check whether *cost* fits within the remaining budget."""
        return (
            not self._revoked
            and self.allocation.spent + cost <= self.allocation.amount
        )

    async def revoke_and_get_unspent(self) -> Decimal:
        """Fence future spending and atomically snapshot refundable funds.

        ``release_delegated_wallet`` shares this lock with ``spend``. A
        quarantined turn therefore either completes its debit before the
        refund is calculated or is refused after revocation; it cannot debit
        after the parent has recovered the unspent allocation.
        """
        self.fence_spending()
        async with self._spend_lock:
            return self.allocation.remaining

    async def prepare_settlement(self) -> Decimal:
        """Fence spending and return the final refundable amount (#4328).

        Under the spend lock any pending provider debit is reconciled first,
        so the amount cannot move afterwards: a spend either completed before
        it or observes the fence. The settlement itself is the creditor
        wallet's (``settle_delegated_allocation``); this wrapper never credits.
        """
        self.fence_spending()
        async with self._spend_lock:
            await self._reconcile_pending_spend()
            self._refund_attempted = True
            return self.allocation.remaining

    async def refund_to_parent(
        self, parent_wallet: WalletProtocol, *, currency: Any
    ) -> Decimal:
        """Fence, serialize, and perform this allocation's one refund.

        The parent deposit intentionally occurs while holding ``_spend_lock``.
        That makes the final child debit/refund ordering atomic from Core's
        perspective: a spend completes before the snapshot, or it observes the
        fence and never debits after the refund.  If provider I/O reports an
        exception after an ambiguous side effect, later calls refuse to replay
        the credit; the caller retains an unsafe cleanup record for operators.
        """

        self.fence_spending()
        async with self._spend_lock:
            await self._reconcile_pending_spend()
            if self._refund_completed:
                return Decimal("0")
            provider = self._durable_allocation_provider(parent_wallet)
            durable_hold = self.allocation.parent_hold_durable
            if durable_hold and provider is None:
                raise RuntimeError(
                    "delegated allocation requires its durable parent provider for release"
                )
            if self._refund_attempted and not durable_hold:
                raise RuntimeError(
                    "delegated wallet refund outcome is uncertain; refusing duplicate credit"
                )
            self._refund_attempted = True
            unspent = self.allocation.remaining
            child_release_provider = self._durable_child_wallet_release_provider(
                parent_wallet
            )
            if child_release_provider is not None:
                released_amount = await child_release_provider.release_and_fence_delegated_child_wallet(
                    allocation_id=self.allocation.allocation_id,
                    currency=currency,
                )
                try:
                    unspent = Decimal(released_amount)
                except (TypeError, ValueError, InvalidOperation) as exc:
                    raise RuntimeError(
                        "durable child release provider returned an invalid amount"
                    ) from exc
                if not unspent.is_finite() or unspent < 0:
                    raise RuntimeError(
                        "durable child release provider returned an invalid amount"
                    )
                # The allocation record is a local presentation cache only.
                # Synchronize it from the provider's authoritative child
                # balance after release so status/logging cannot claim the
                # old process's volatile spend total.
                self.allocation.spent = max(
                    Decimal("0"), self.allocation.amount - unspent
                )
            elif self._durable_child_wallet_provider(parent_wallet) is not None:
                raise RuntimeError(
                    "durably provisioned delegated child requires a provider-owned "
                    "child-fencing release contract"
                )
            elif unspent <= 0:
                self._refund_completed = True
                return unspent
            elif durable_hold:
                released = await provider.release_delegated_allocation(  # type: ignore[union-attr]
                    allocation_id=self.allocation.allocation_id,
                    amount=unspent,
                    currency=currency,
                )
                if released is not True:
                    raise RuntimeError("parent wallet refused durable delegated budget refund")
            else:
                deposited = await parent_wallet.deposit(
                    unspent,
                    currency,
                    to_audit=False,
                    memo=f"budget release from child {self.allocation.child_did}",
                )
                if deposited is not True:
                    raise RuntimeError("parent wallet refused delegated budget refund")
            # If the parent is itself budgeted (a grandchild being released
            # back into its budgeted parent), restore headroom only after the
            # single confirmed credit.
            if isinstance(parent_wallet, DelegatedWallet):
                parent_wallet.restore_headroom(unspent)
            self._refund_completed = True
            return unspent

    # ------------------------------------------------------------------
    # WalletProtocol drop-in surface (#2113).
    #
    # A child's spend paths (backups/anchoring in ``agent/backup.py`` and
    # ``features/sovereignty``, metered LLM cost, etc.) call the wallet's
    # ``can_afford`` / ``transfer`` — NOT ``spend``. So for the budget to be
    # enforced, ``child.wallet`` is set to this DelegatedWallet and it must be a
    # drop-in: override the spend-affecting methods with the ceiling check and
    # delegate everything else (``deposit``/``_balances``/``initialize``/…) to the
    # wrapped funded wallet via ``__getattr__``.
    # ------------------------------------------------------------------

    def can_afford(self, amount: Decimal, currency: Any = None) -> bool:
        """True only if *amount* is within BOTH the remaining budget ceiling and
        the wrapped wallet's funds."""
        if not self.can_spend(amount):
            return False
        currency = currency or _default_currency_for(self._wallet)
        return self._wallet.can_afford(amount, currency)

    async def transfer(
        self, amount: Decimal, memo: str = "", currency: Any = None
    ) -> bool:
        """Ceiling-enforced transfer — the drop-in for ``WalletAgent.transfer``.

        Routes through :meth:`spend`, so an overspend raises
        ``BudgetExceededError`` and a successful debit advances ``allocation.spent``.
        """
        return await self.spend(amount, memo, currency)

    def get_balance(self, currency: Any = None, balance_type: str = "main") -> Decimal:
        """Spendable balance = the smaller of the wrapped wallet's balance and the
        remaining budget, so a child never appears to hold more than its ceiling."""
        currency = currency or _default_currency_for(self._wallet)
        wrapped = self._wallet.get_balance(currency, balance_type)
        if balance_type == "main":
            return min(wrapped, self.remaining)
        return wrapped

    def restore_headroom(self, amount: Decimal) -> None:
        """Reduce ``allocation.spent`` by *amount*, restoring budget headroom.

        Called ONLY for an explicit budget refund — when a budgeted grandchild's
        unspent hold is released back into this (budgeted) child
        (``release_delegated_wallet``). This is deliberately NOT wired into
        ``deposit``: a normal external top-up must not restore budget headroom, or
        the child could spend past its ceiling after any deposit. Bounded at 0 so
        a refund can never lift ``spent`` below zero / inflate the ceiling beyond
        ``allocation.amount``. ``deposit`` itself is delegated to the wrapped
        wallet unchanged (via ``__getattr__``)."""
        self.allocation.spent = max(
            Decimal("0"), self.allocation.spent - Decimal(amount)
        )

    def __getattr__(self, name: str) -> Any:
        """Delegate any attribute this wrapper doesn't define to the wrapped
        wallet, so DelegatedWallet is a transparent drop-in (deposit, _balances,
        initialize, provider-specific helpers, …). Only ``transfer`` /
        ``can_afford`` / ``get_balance`` are overridden above to enforce the
        ceiling. ``_wallet`` itself is a real instance attribute set in __init__,
        so this never recurses on it."""
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        wallet = self.__dict__.get("_wallet")
        if wallet is None:
            raise AttributeError(name)
        return getattr(wallet, name)

    async def spend(
        self,
        cost: Decimal,
        memo: str,
        currency: Any = None,
    ) -> bool:
        """Spend from the delegated budget.

        Args:
            cost: Amount to spend.
            memo: Human-readable description of the spend.
            currency: Currency to use.

        Returns:
            True on success.

        Raises:
            BudgetExceededError: If the spend would exceed the ceiling.
        """
        currency = currency or _default_currency_for(self._wallet)

        if cost <= 0:
            raise ValueError("Spend amount must be positive")

        async with self._spend_lock:
            await self._reconcile_pending_spend()
            if not self.can_spend(cost):
                currency_value = _currency_value(currency)
                raise BudgetExceededError(
                    f"Transaction of {cost} {currency_value} would exceed budget ceiling. "
                    f"Ceiling: {self.allocation.amount}, "
                    f"Spent: {self.allocation.spent}, "
                    f"Remaining: {self.allocation.remaining}, "
                    f"Requested: {cost}"
                )

            provider = self._durable_debit_provider()
            self.allocation.next_spend_sequence += 1
            idempotency_key = (
                f"delegated-spend:{self.allocation.allocation_id}:"
                f"{self.allocation.next_spend_sequence}"
            )
            intent_id = await provider.prepare_debit_intent(
                idempotency_key=idempotency_key,
                amount=cost,
                memo=memo,
                currency=currency,
            )
            if not isinstance(intent_id, str) or not intent_id:
                raise RuntimeError("provider returned no durable delegated debit intent ID")
            intent = DelegatedSpendIntent(
                intent_id=intent_id,
                idempotency_key=idempotency_key,
                amount=cost,
                currency=_currency_value(currency),
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            # The durable provider intent is prepared before any debit I/O.
            # Keep its reference until the provider proves the debit outcome.
            self.allocation.pending_spend_intent = intent
            success = await provider.execute_debit_intent(intent_id)
            if not success:
                self.allocation.pending_spend_intent = None
                return False

            self.allocation.spent += cost
            self.allocation.pending_spend_intent = None
            self._record_spend(cost, _currency_value(currency), memo)

            logger.info(
                "Delegated spend: %s %s for '%s'. Spent: %s/%s",
                cost, _currency_value(currency), memo,
                self.allocation.spent, self.allocation.amount,
            )
            return True

    def _record_spend(self, cost: Decimal, currency_value: str, memo: str) -> None:
        """Record only a confirmed/reconciled debit; never an ambiguous one."""

        self.transactions.append({
                "type": "delegated_spend",
                "currency": currency_value,
                "amount": str(cost),
                "memo": memo,
                "spent_total": str(self.allocation.spent),
                "remaining": str(self.allocation.remaining),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

    def get_status(self) -> dict:
        """Return a summary of the delegated budget status."""
        return {
            "child_did": self.allocation.child_did,
            "parent_did": self.allocation.parent_did,
            "ceiling": str(self.allocation.amount),
            "spent": str(self.allocation.spent),
            "remaining": str(self.allocation.remaining),
            "is_exhausted": self.allocation.is_exhausted,
            "transaction_count": len(self.transactions),
            "pending_spend_intent": (
                self.allocation.pending_spend_intent.intent_id
                if self.allocation.pending_spend_intent is not None
                else None
            ),
        }


async def create_delegated_wallet(
    parent_wallet: WalletProtocol,
    parent_did: str,
    child_did: str,
    budget: Decimal,
    currency: Any = None,
) -> DelegatedWallet:
    """Create a delegated wallet by holding budget from the parent.

    This implements the "hold" phase of the hold/release lifecycle.  A modern
    durable provider atomically holds and provisions the child through its own
    storage contract. Legacy providers retain the historical affordability /
    transfer / in-memory-child path.

    Args:
        parent_wallet: The parent's WalletAgent (will be debited).
        parent_did: DID of the parent agent.
        child_did: DID of the child agent.
        budget: Amount to delegate.
        currency: Currency for the delegation.

    Returns:
        A DelegatedWallet for the child agent.

    Raises:
        ValueError: If budget is non-positive or parent has insufficient funds.
    """
    if budget <= 0:
        raise ValueError("Budget must be positive")

    currency = currency or _default_currency_for(parent_wallet)

    # The child DID is minted before this call and is the durable identity of a
    # single spawn.  Derive the hold key from it rather than creating a fresh
    # random key here: after a crash between parent debit and child setup, the
    # manager can repeat the same child creation without taking a second hold.
    allocation_key = hashlib.sha256(
        f"delegated-allocation:v1\x00{parent_did}\x00{child_did}".encode("utf-8")
    ).hexdigest()
    allocation = BudgetAllocation(
        child_did=child_did,
        amount=budget,
        parent_did=parent_did,
        allocation_id=allocation_key,
    )
    # A direct durable parent can atomically persist the hold and the
    # allocation identity before any child construction.  Keep nested
    # DelegatedWallet parents on their ceiling-enforced transfer path: bypassing
    # that wrapper would debit the root wallet without consuming the parent's
    # delegated headroom.
    allocation_provider = (
        None
        if isinstance(parent_wallet, DelegatedWallet)
        else DelegatedWallet._durable_allocation_provider(parent_wallet)
    )
    child_wallet_provider = (
        None
        if isinstance(parent_wallet, DelegatedWallet)
        else DelegatedWallet._durable_child_wallet_provider(parent_wallet)
    )
    child_wallet: WalletProtocol | None = None
    success: bool | None = None
    if child_wallet_provider is not None:
        # This is deliberately before any synchronous can_afford preflight.
        # A retry can arrive after the original durable hold made the cache look
        # insufficient; the provider's allocation key is the authority and
        # returns the existing child without taking another hold.
        child_wallet = await child_wallet_provider.reserve_and_provision_delegated_child_wallet(
            allocation_id=allocation.allocation_id,
            child_did=child_did,
            amount=budget,
            memo=f"budget hold for child {child_did}",
            currency=currency,
        )
        if child_wallet is None:
            raise ValueError("Failed to debit parent wallet for budget hold")
        allocation.parent_hold_durable = True
    elif allocation_provider is not None:
        # The durable idempotency path must precede stale in-memory affordability
        # checks. Older durable providers may not yet provision children, but
        # their reserve operation still atomically decides whether a hold exists
        # or can be afforded.
        success = await allocation_provider.reserve_delegated_allocation(
            allocation_id=allocation.allocation_id,
            child_did=child_did,
            amount=budget,
            memo=f"budget hold for child {child_did}",
            currency=currency,
        )
        allocation.parent_hold_durable = True
    else:
        # Preserve the legacy provider path, which has no durable allocation
        # record to reconcile and therefore needs the historical local preflight.
        if not parent_wallet.can_afford(budget, currency):
            parent_balance = parent_wallet.get_balance(currency, "main")
            currency_value = _currency_value(currency)
            raise ValueError(
                f"Parent has insufficient funds. "
                f"Need {budget} {currency_value}, have {parent_balance} {currency_value}"
            )
        success = await parent_wallet.transfer(
            budget,
            f"budget hold for child {child_did}",
            currency,
        )
    if child_wallet is None and success is not True:
        raise ValueError("Failed to debit parent wallet for budget hold")

    # Transactional after the debit: if child-wallet construction/init fails, the
    # parent has already been debited, so refund the hold before propagating —
    # otherwise the funds are stranded (#2113, codex).
    try:
        if child_wallet is not None:
            return DelegatedWallet(wallet=child_wallet, allocation=allocation)
        # Construct from the CONCRETE wallet class: when the parent's wallet is
        # itself a DelegatedWallet (a budgeted child spawning a budgeted
        # grandchild), unwrap to the underlying funded wallet — DelegatedWallet's
        # constructor is (wallet, allocation), not the funded-wallet constructor,
        # so nested budgeted spawns would otherwise raise. The hold above still
        # went through the parent's (delegated) ceiling.
        base_wallet = (
            parent_wallet._wallet
            if isinstance(parent_wallet, DelegatedWallet)
            else parent_wallet
        )
        wallet_cls = type(base_wallet)
        child_wallet = wallet_cls(
            agent_id=child_did,
            initial_balance=Decimal("0"),
            initial_currency=currency,
        )
        await child_wallet.initialize()
        # Deposit full budget to main (bypass the 90/10 split used for deposits)
        child_wallet._balances[currency]["main"] = budget
    except Exception:
        try:
            if allocation.parent_hold_durable:
                if allocation_provider is None or not await allocation_provider.release_delegated_allocation(
                    allocation_id=allocation.allocation_id,
                    amount=budget,
                    currency=currency,
                ):
                    raise RuntimeError("durable budget hold release was not acknowledged")
            else:
                await parent_wallet.deposit(
                    budget,
                    currency,
                    to_audit=False,
                    memo=f"budget hold refund (child wallet setup failed) for {child_did}",
                )
            # If the parent is itself budgeted, the failed hold incremented its
            # allocation.spent — restore that headroom too, mirroring the normal
            # release path (otherwise a failed nested spawn permanently shrinks
            # the parent's budget until termination).
            if isinstance(parent_wallet, DelegatedWallet):
                parent_wallet.restore_headroom(budget)
        except Exception:  # noqa: BLE001
            logger.error(
                "CRITICAL: budget hold for child %s could not be refunded after a "
                "setup failure — parent funds may be stranded.", child_did,
            )
        raise

    logger.info(
        "Created delegated wallet: child=%s, budget=%s %s, parent=%s",
        child_did, budget, _currency_value(currency), parent_did,
    )

    return DelegatedWallet(wallet=child_wallet, allocation=allocation)


async def release_delegated_wallet(
    delegated_wallet: DelegatedWallet,
    parent_wallet: WalletProtocol,
    currency: Any = None,
) -> Decimal:
    """Release a delegated wallet, returning unspent funds to the parent.

    This implements the "release" phase of the hold/release lifecycle:
    1. Calculates unspent = ceiling - spent.
    2. Credits the unspent amount back to the parent wallet.

    Args:
        delegated_wallet: The child's delegated wallet.
        parent_wallet: The parent's WalletAgent (will be credited).
        currency: Currency for the release.

    Returns:
        The amount returned to the parent.
    """
    currency = currency or _default_currency_for(parent_wallet)
    unspent = await delegated_wallet.refund_to_parent(
        parent_wallet, currency=currency
    )

    logger.info(
        "Released delegated wallet: child=%s, returned=%s %s, spent=%s %s",
        delegated_wallet.allocation.child_did,
        unspent, _currency_value(currency),
        delegated_wallet.spent, _currency_value(currency),
    )

    return unspent


def _default_currency_for(wallet: WalletProtocol) -> Any:
    """Return the wallet's FIL-like currency key without importing wallet code."""
    balances = getattr(wallet, "_balances", {})
    for currency in balances:
        if getattr(currency, "value", currency) == "FIL":
            return currency
    if balances:
        return next(iter(balances))
    return "FIL"


def _currency_value(currency: Any) -> str:
    return str(getattr(currency, "value", currency))


def _wallet_currency_key(wallet: object, currency: Any) -> Any:
    """The key the reserve named ``currency`` by, for ``wallet``'s settlement.

    A delegated allocation is reserved with ``_default_currency_for(wallet)``
    (``create_delegated_wallet``), the wallet's own balance key read the
    same way; its obligation records only that key's value (``"FIL"``). The
    settlement call is given the key the reserve used, so the reserve and its
    settlement name the currency to the wallet identically, whatever key
    type it uses (#4328). A wallet with no balance under such a key is given
    the recorded value, which is what ``_default_currency_for`` reserves with
    then.
    """
    value = _currency_value(currency)
    for key in getattr(wallet, "_balances", None) or ():
        if _currency_value(key) == value:
            return key
    return currency
