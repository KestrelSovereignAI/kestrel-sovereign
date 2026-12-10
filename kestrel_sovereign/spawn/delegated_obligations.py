"""The host's durable pointer to every unsettled delegated refund (#4328).

A spawned child's unspent budget is owed back to its creditor: the parent
whose wallet reserved the allocation. Exactly-once payment is the creditor
wallet's own guarantee (it credits and marks the allocation released in one
transaction keyed by the allocation, see ``delegated_wallet``). What the host
keeps here is the pointer that makes the debt visible and settleable after a
crash: one record per ``(allocation_id, creditor agent_id)``, recording the
allocation, the creditor's DID, the amount and the currency (rv-4328-4).

The record is committed before the in-memory ``_child_budgets`` hold is
dropped, and before any refund call is made (C1a). It is removed, as settled,
only after the creditor wallet's status read confirms the allocation
released (ct-4328-3 Part C (2)). A refund is never re-targeted to another
wallet.

States (ct-4328-3 Part C (6)):

* ``open``: not deferred, so it carries no reason. ``amount`` is ``None``
  until the debtor's own release fixes it: while the debtor's storage has
  not let go the release gate holds the refund (``AgentReleaseHeld``), and
  the record only makes the debt visible. A record with no amount is never
  settled by core; if no hold in this process owns it (a restart ended it),
  health names it ``stranded``, for an operator.
* ``deferred``: carries exactly one reason from the CLOSED set
  ``DEFERRAL_REASONS``. ``operator_conflict_hold`` also carries exactly one
  source tag from ``HOLD_SOURCES``; it is terminal until an operator acts,
  and core neither reads nor calls for it.

Settlement passes (ct-4328-3 Part C (5)): a pass runs only when triggered
(``SETTLEMENT_TRIGGERS``), and never twice for one obligation within
``SETTLEMENT_PASS_MIN_INTERVAL``. The (f) streak and its first-failure time
are durable on the record, survive a restart and reset only when the status
read no longer fails that way. ``DelegatedObligationStore.report`` is the one
programmatic read of all of it.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable, Optional

from kestrel_sovereign.spawn.durable_json import write_json_atomically

DELEGATED_OBLIGATIONS_FILENAME = ".kestrel-delegated-obligations.json"
_STORE_VERSION = 2

STATE_OPEN = "open"
STATE_DEFERRED = "deferred"
_STATES = frozenset({STATE_OPEN, STATE_DEFERRED})

# ---------------------------------------------------------------------------
# (6) Deferral reasons: a CLOSED set. A reason not in it is a defect.
# ---------------------------------------------------------------------------

#: Leaf-first, evaluated before (1): an open descendant obligation exists.
DEFER_AWAITING_CHILD_SETTLEMENT = "awaiting_child_settlement"
#: (3) held with ``durable_child``; and (5)(b) for a wrong-path call.
DEFER_REQUIRES_CHILD_FENCING_RELEASE = "requires_child_fencing_release"
#: (4) nothing remains and the wallet declares no spent-allocation close.
DEFER_REQUIRES_WALLET_ZERO_CLOSE = "requires_wallet_zero_close"
#: (5)(b) fence branch. #4328 PR-B only: no PR-A path produces it.
DEFER_FENCE_FAILED_RETRYING = "fence_failed_retrying"
#: (5)(f), and an (f)-class error at (1).
DEFER_READ_UNAVAILABLE_RETRYING = "read_unavailable_retrying"
#: Terminal until an operator acts; never retried. Carries a source tag.
DEFER_OPERATOR_CONFLICT_HOLD = "operator_conflict_hold"

DEFERRAL_REASONS: tuple[str, ...] = (
    DEFER_AWAITING_CHILD_SETTLEMENT,
    DEFER_REQUIRES_CHILD_FENCING_RELEASE,
    DEFER_REQUIRES_WALLET_ZERO_CLOSE,
    DEFER_FENCE_FAILED_RETRYING,
    DEFER_READ_UNAVAILABLE_RETRYING,
    DEFER_OPERATOR_CONFLICT_HOLD,
)

# ---------------------------------------------------------------------------
# operator_conflict_hold source tags: a closed set, one per hold.
# ---------------------------------------------------------------------------

#: (2a), (2b) and (5)(a): a released record that does not match.
SOURCE_AMOUNT_MISMATCH = "amount_mismatch"
#: (5)(c): the call raised and the read shows held, no durable child.
SOURCE_RELEASE_REJECTED = "release_rejected"
#: (5)(d): the call returned and the read still shows held.
SOURCE_CALL_RETURNED_STILL_HELD = "call_returned_still_held"
#: (1) and (5)(e): the status read failed outside (f) and NotFound.
SOURCE_STATUS_READ_ERROR = "status_read_error"
#: (1) and (5)(e): the status read raised the wallet's declared NotFound.
SOURCE_ALLOCATION_NOT_FOUND = "allocation_not_found"
#: (5)(b) fence bound. #4328 PR-B only: no PR-A path produces it.
SOURCE_FENCE_BOUND_EXCEEDED = "fence_bound_exceeded"
#: The (f) bound, reached from (1) or (5)(f).
SOURCE_STATUS_READ_UNAVAILABLE = "status_read_unavailable"

HOLD_SOURCES: tuple[str, ...] = (
    SOURCE_AMOUNT_MISMATCH,
    SOURCE_RELEASE_REJECTED,
    SOURCE_CALL_RETURNED_STILL_HELD,
    SOURCE_STATUS_READ_ERROR,
    SOURCE_ALLOCATION_NOT_FOUND,
    SOURCE_FENCE_BOUND_EXCEEDED,
    SOURCE_STATUS_READ_UNAVAILABLE,
)

# ---------------------------------------------------------------------------
# (5) Settlement passes: what triggers one, and how often one may run.
# ---------------------------------------------------------------------------

#: The debtor's own release, once its pointer is committed: one pass over
#: that obligation.
TRIGGER_DEBTOR_RELEASE = "debtor_release"
#: The operator's settle request for a live creditor: one pass over every
#: obligation owed to it and the obligations owed to their debtors.
TRIGGER_OPERATOR = "operator"
SETTLEMENT_TRIGGERS: tuple[str, ...] = (TRIGGER_DEBTOR_RELEASE, TRIGGER_OPERATOR)

#: The least time between two completed passes over one obligation. A pass
#: triggered sooner skips that obligation; so every pass the bounds below
#: count is at least this far from the one before.
SETTLEMENT_PASS_MIN_INTERVAL = timedelta(seconds=60)
#: (5)(f): this many consecutive (f) passes move the obligation to
#: operator_conflict_hold (status_read_unavailable).
READ_UNAVAILABLE_PASS_BOUND = 3
#: (5)(f): wall-clock time since the first (f) failure that does the same,
#: at the first (f) pass after it. Not subject to the minimum interval.
READ_UNAVAILABLE_AGE_BOUND = timedelta(hours=24)

#: Where an (f) failure happened in a pass: at (1), or at (5)'s fresh read.
READ_UNAVAILABLE_AT_STATUS = "status"
READ_UNAVAILABLE_AFTER_CALL = "after_call"

#: How many recent passes the report keeps, with their (f) occurrences.
_PASS_LOG_LIMIT = 64


class DelegatedObligationStoreError(RuntimeError):
    """The obligation file cannot be read: no obligation may be assumed absent."""


class DelegatedRefundHeld(RuntimeError):
    """A delegated refund in operator_conflict_hold; it is never retried.

    Its obligation stays recorded with its source tag, and is reported in
    health.
    """

    def __init__(self, obligation: "DelegatedRefundObligation") -> None:
        super().__init__(
            f"Delegated refund of allocation {obligation.allocation_id} to "
            f"{obligation.creditor_did} is held ({obligation.reason}, source "
            f"{obligation.source}): {obligation.detail}"
        )
        self.obligation = obligation
        self.reason = obligation.reason
        self.source = obligation.source


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp {value!r} has no time zone")
    return parsed


def _is_amount(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        amount = Decimal(value)
    except (InvalidOperation, ValueError):
        return False
    return amount.is_finite() and amount >= 0


@dataclass(frozen=True)
class DelegatedRefundObligation:
    """One delegated refund owed to its original creditor."""

    allocation_id: str
    creditor_agent_id: str
    creditor_did: str
    creditor_name: str
    debtor_name: str
    debtor_did: str
    allocation_amount: str
    currency: str
    state: str
    amount: Optional[str] = None
    reason: Optional[str] = None
    source: Optional[str] = None
    detail: str = ""
    created_at: str = ""
    updated_at: str = ""
    #: The C9 age: when the obligation was first deferred. A reason change
    #: never resets it.
    first_deferred_at: Optional[str] = None
    #: When the last completed settlement pass over it ended.
    last_pass_at: Optional[str] = None
    #: (5)(f): consecutive (f) passes, and when the first of them happened.
    read_unavailable_streak: int = 0
    read_unavailable_since: Optional[str] = None

    @property
    def key(self) -> tuple[str, str]:
        return (self.allocation_id, self.creditor_agent_id)

    @property
    def is_operator_hold(self) -> bool:
        return self.state == STATE_DEFERRED and self.reason == DEFER_OPERATOR_CONFLICT_HOLD

    def validate(self) -> None:
        """Raise ``ValueError`` unless every field is a valid obligation."""
        if self.state not in _STATES:
            raise ValueError(f"unknown delegated obligation state {self.state!r}")
        if not self.allocation_id or not self.creditor_agent_id:
            raise ValueError("a delegated obligation needs its allocation and creditor")
        if self.state == STATE_OPEN and (self.reason is not None or self.source is not None):
            raise ValueError("an open obligation carries no reason or source")
        if self.state == STATE_DEFERRED:
            if self.reason not in DEFERRAL_REASONS:
                raise ValueError(f"unknown deferral reason {self.reason!r}")
            if self.reason == DEFER_OPERATOR_CONFLICT_HOLD:
                if self.source not in HOLD_SOURCES:
                    raise ValueError(f"unknown operator_conflict_hold source {self.source!r}")
            elif self.source is not None:
                raise ValueError("only operator_conflict_hold carries a source")
            if self.first_deferred_at is None:
                raise ValueError("a deferred obligation records when it was first deferred")
        if self.amount is not None and not _is_amount(self.amount):
            raise ValueError(f"amount {self.amount!r} is not a non-negative number")
        if not _is_amount(self.allocation_amount):
            raise ValueError(f"allocation amount {self.allocation_amount!r} is not a number")
        if type(self.read_unavailable_streak) is not int or self.read_unavailable_streak < 0:
            raise ValueError("the (f) streak is a non-negative integer")
        for stamp in (self.first_deferred_at, self.last_pass_at, self.read_unavailable_since):
            if stamp is not None:
                _parse_timestamp(stamp)

    def to_payload(self) -> dict[str, object]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_payload(cls, payload: object) -> "DelegatedRefundObligation":
        if not isinstance(payload, dict):
            raise DelegatedObligationStoreError("delegated obligation record is not an object")
        try:
            record = cls(**payload)
            # An unknown state, reason or source, or an empty key, is as
            # malformed as a missing field: every reader sees one store error.
            record.validate()
        except (TypeError, ValueError) as error:
            raise DelegatedObligationStoreError(
                f"delegated obligation record is malformed: {error}"
            ) from error
        return record


@dataclass(frozen=True)
class SettlementPassRecord:
    """One completed settlement pass, with its (f) occurrences."""

    pass_id: str
    trigger: str
    started_at: str
    finished_at: str
    obligations: int
    read_unavailable: int

    @classmethod
    def from_payload(cls, payload: object) -> "SettlementPassRecord":
        if not isinstance(payload, dict) or set(payload) != {
            field.name for field in fields(cls)
        }:
            raise DelegatedObligationStoreError("settlement pass record is malformed")
        record = cls(**payload)
        if record.trigger not in SETTLEMENT_TRIGGERS or not all(
            type(count) is int and count >= 0
            for count in (record.obligations, record.read_unavailable)
        ):
            raise DelegatedObligationStoreError("settlement pass record is malformed")
        return record


# ---------------------------------------------------------------------------
# What one pass may do to one obligation
# ---------------------------------------------------------------------------


def pass_is_due(record: DelegatedRefundObligation, now: datetime) -> bool:
    """Whether a pass may run over ``record`` now (the minimum interval)."""
    if record.last_pass_at is None:
        return True
    return now - _parse_timestamp(record.last_pass_at) >= SETTLEMENT_PASS_MIN_INTERVAL


def has_open_descendant_obligation(
    record: DelegatedRefundObligation, records: Iterable[DelegatedRefundObligation],
) -> bool:
    """Leaf-first (rv-4328-3): whether an unsettled obligation is owed to
    ``record``'s debtor.

    A child's refund to its parent changes what the parent can refund, so
    the parent's refund waits for it. A deeper obligation matters only
    through the one owed to the debtor, so this direct check is the whole
    dependency.
    """
    return any(
        other.creditor_agent_id == record.debtor_did and other.key != record.key
        for other in records
    )


def leaf_first(
    scope: Iterable[DelegatedRefundObligation],
    records: Iterable[DelegatedRefundObligation],
) -> list[DelegatedRefundObligation]:
    """``scope`` ordered so an obligation comes after those owed to its debtor."""
    owed_to: dict[str, list[DelegatedRefundObligation]] = {}
    for record in records:
        owed_to.setdefault(record.creditor_agent_id, []).append(record)
    depths: dict[tuple[str, str], int] = {}

    def depth(record: DelegatedRefundObligation, path: frozenset) -> int:
        if record.key in depths:
            return depths[record.key]
        if record.key in path:
            return 0
        children = owed_to.get(record.debtor_did, ())
        value = 1 + max(
            (depth(child, path | {record.key}) for child in children), default=-1,
        )
        depths[record.key] = value
        return value

    ordered = list(scope)
    return sorted(ordered, key=lambda record: depth(record, frozenset()))


def with_descendant_obligations(
    roots: Iterable[DelegatedRefundObligation],
    records: Iterable[DelegatedRefundObligation],
) -> list[DelegatedRefundObligation]:
    """``roots`` and every obligation owed, transitively, to their debtors."""
    records = list(records)
    found: dict[tuple[str, str], DelegatedRefundObligation] = {}
    pending = list(roots)
    while pending:
        record = pending.pop()
        if record.key in found:
            continue
        found[record.key] = record
        pending.extend(
            other for other in records if other.creditor_agent_id == record.debtor_did
        )
    return list(found.values())


def deferred_after_pass(
    record: DelegatedRefundObligation,
    *,
    reason: str,
    source: Optional[str],
    detail: str,
    now: datetime,
    read_made: bool,
    read_unavailable_at: Optional[str],
) -> DelegatedRefundObligation:
    """``record`` deferred by one completed pass, with the (f) bound applied.

    An (f) pass is one whose status read failed in (f)'s class, at (1) or at
    (5)'s fresh read. The streak counts consecutive (f) passes and keeps the
    time of the first; it resets only at a pass whose reads no longer failed
    that way. A pass that made no read (``awaiting_child_settlement``)
    leaves it as it was. Once the streak reaches
    ``READ_UNAVAILABLE_PASS_BOUND``, or ``READ_UNAVAILABLE_AGE_BOUND`` of
    wall-clock time has passed since its first failure, the obligation moves
    to operator_conflict_hold (``status_read_unavailable``).
    """
    if reason not in DEFERRAL_REASONS:
        raise ValueError(f"unknown deferral reason {reason!r}")
    if read_unavailable_at not in (
        None, READ_UNAVAILABLE_AT_STATUS, READ_UNAVAILABLE_AFTER_CALL,
    ):
        raise ValueError(f"unknown (f) read {read_unavailable_at!r}")
    streak = record.read_unavailable_streak
    since = record.read_unavailable_since
    if read_unavailable_at is not None:
        streak, since = streak + 1, since or _timestamp(now)
    elif read_made:
        streak, since = 0, None
    if reason == DEFER_READ_UNAVAILABLE_RETRYING:
        if since is None:
            raise ValueError("read_unavailable_retrying needs an (f) failure in this pass")
        if (
            streak >= READ_UNAVAILABLE_PASS_BOUND
            or now - _parse_timestamp(since) >= READ_UNAVAILABLE_AGE_BOUND
        ):
            reason, source = DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_UNAVAILABLE
            detail = (
                f"the wallet's status read was unavailable for {streak} "
                f"consecutive pass(es) since {since}: {detail}"
            )
    return replace(
        record,
        state=STATE_DEFERRED,
        reason=reason,
        source=source,
        detail=detail,
        first_deferred_at=record.first_deferred_at or _timestamp(now),
        last_pass_at=_timestamp(now),
        read_unavailable_streak=streak,
        read_unavailable_since=since,
    )


#: Why a pass did not route an obligation it was asked to: none of these is a
#: deferral reason, and none changes the obligation.
SKIPPED_OPERATOR_CONFLICT_HOLD = "operator_conflict_hold"
SKIPPED_AMOUNT_NOT_FIXED = "amount_not_fixed"
SKIPPED_MIN_INTERVAL = "min_interval"
SKIPPED_CREDITOR_NOT_LIVE = "creditor_not_live"
SKIPPED_RELEASE_IN_PROGRESS = "release_in_progress"
#: The record changed or was removed (an operator resolved it) while the pass
#: awaited the wallet: the pass writes nothing back for it.
SKIPPED_CHANGED_DURING_PASS = "changed_during_pass"


@dataclass(frozen=True)
class ObligationPassResult:
    """What one settlement pass did with one obligation.

    ``outcome`` is ``settled``, ``deferred`` (with ``reason``, and ``source``
    for a hold) or ``skipped`` (with ``skipped_because``; the obligation is
    unchanged and the pass is not counted for it).
    """

    allocation_id: str
    creditor_agent_id: str
    outcome: str
    reason: Optional[str] = None
    source: Optional[str] = None
    detail: str = ""
    skipped_because: Optional[str] = None
    obligation: Optional[DelegatedRefundObligation] = None

    def to_payload(self) -> dict[str, object]:
        return {
            "allocation_id": self.allocation_id,
            "creditor_agent_id": self.creditor_agent_id,
            "outcome": self.outcome,
            "reason": self.reason,
            "source": self.source,
            "detail": self.detail,
            "skipped_because": self.skipped_because,
        }


@dataclass(frozen=True)
class DelegatedSettlementPass:
    """One settlement pass: its log entry and what it did with each obligation."""

    record: SettlementPassRecord
    results: tuple[ObligationPassResult, ...]

    def routed(self) -> list[ObligationPassResult]:
        """The obligations this pass read or deferred (not those it skipped)."""
        return [result for result in self.results if result.outcome != "skipped"]


def _record_id(allocation_id: str, creditor_agent_id: str) -> str:
    return json.dumps([allocation_id, creditor_agent_id], separators=(",", ":"))


class DelegatedObligationStore:
    """``agent_data/.kestrel-delegated-obligations.json`` under the host's base.

    It sits beside the spawn authority registry, on the same durable rail.
    Every change rewrites the whole file atomically, so a returned
    :meth:`record` is committed.
    """

    def __init__(self, base_data_dir: Path) -> None:
        self.path = (
            Path(base_data_dir).expanduser().resolve()
            / "agent_data"
            / DELEGATED_OBLIGATIONS_FILENAME
        )
        self._lock = threading.RLock()

    def _read(self) -> tuple[dict[str, DelegatedRefundObligation], list[SettlementPassRecord]]:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}, []
        except OSError as error:
            raise DelegatedObligationStoreError(
                f"delegated obligations at {self.path} cannot be read: {error}"
            ) from error
        try:
            document = json.loads(text)
        except ValueError as error:
            raise DelegatedObligationStoreError(
                f"delegated obligations at {self.path} are not JSON: {error}"
            ) from error
        if not isinstance(document, dict) or document.get("version") != _STORE_VERSION:
            raise DelegatedObligationStoreError(
                f"delegated obligations at {self.path} have an unknown version"
            )
        records = document.get("obligations")
        passes = document.get("passes")
        if not isinstance(records, list) or not isinstance(passes, list):
            raise DelegatedObligationStoreError(
                f"delegated obligations at {self.path} are malformed"
            )
        result: dict[str, DelegatedRefundObligation] = {}
        for payload in records:
            record = DelegatedRefundObligation.from_payload(payload)
            result[_record_id(*record.key)] = record
        return result, [SettlementPassRecord.from_payload(payload) for payload in passes]

    def _save(
        self,
        records: dict[str, DelegatedRefundObligation],
        passes: list[SettlementPassRecord],
    ) -> None:
        write_json_atomically(
            self.path,
            {
                "version": _STORE_VERSION,
                "obligations": [
                    records[record_id].to_payload() for record_id in sorted(records)
                ],
                "passes": [asdict(entry) for entry in passes[-_PASS_LOG_LIMIT:]],
            },
        )

    def record(self, obligation: DelegatedRefundObligation) -> DelegatedRefundObligation:
        """Commit ``obligation``, replacing the record with its key."""
        obligation.validate()
        with self._lock:
            records, passes = self._read()
            record_id = _record_id(*obligation.key)
            existing = records.get(record_id)
            now = _timestamp(utc_now())
            obligation = replace(
                obligation,
                created_at=(existing.created_at if existing else "") or obligation.created_at or now,
                updated_at=now,
            )
            records[record_id] = obligation
            self._save(records, passes)
            return obligation

    def record_if_unchanged(
        self, expected: DelegatedRefundObligation, obligation: DelegatedRefundObligation,
    ) -> Optional[DelegatedRefundObligation]:
        """Commit ``obligation`` only while ``expected`` is still the record.

        A settlement pass reads an obligation, awaits the creditor wallet,
        then writes what it found. This writes nothing, and returns None,
        when the record changed or was removed in the meantime (another
        pass, or an operator resolving it), so a pass never writes back a
        record it did not read: a lost streak, or a resolved or settled
        obligation brought back.
        """
        if obligation.key != expected.key:
            raise ValueError("an obligation may only replace the record with its own key")
        obligation.validate()
        with self._lock:
            records, passes = self._read()
            record_id = _record_id(*expected.key)
            if records.get(record_id) != expected:
                return None
            obligation = replace(
                obligation,
                created_at=expected.created_at or obligation.created_at,
                updated_at=_timestamp(utc_now()),
            )
            records[record_id] = obligation
            self._save(records, passes)
            return obligation

    def settle(self, allocation_id: str, creditor_agent_id: str) -> None:
        """Mark one obligation settled: its record is removed, durably."""
        with self._lock:
            records, passes = self._read()
            if records.pop(_record_id(allocation_id, creditor_agent_id), None) is not None:
                self._save(records, passes)

    def settle_if_unchanged(self, expected: DelegatedRefundObligation) -> bool:
        """Mark ``expected`` settled only while it is still the record.

        False, writing nothing, when the record changed or was removed after
        the pass read it (see :meth:`record_if_unchanged`).
        """
        with self._lock:
            records, passes = self._read()
            record_id = _record_id(*expected.key)
            if records.get(record_id) != expected:
                return False
            records.pop(record_id)
            self._save(records, passes)
            return True

    def record_pass(
        self, *, trigger: str, started_at: datetime, finished_at: datetime,
        obligations: int, read_unavailable: int,
    ) -> SettlementPassRecord:
        """Log one completed settlement pass with its (f) occurrences."""
        if trigger not in SETTLEMENT_TRIGGERS:
            raise ValueError(f"unknown settlement trigger {trigger!r}")
        entry = SettlementPassRecord(
            pass_id=uuid.uuid4().hex,
            trigger=trigger,
            started_at=_timestamp(started_at),
            finished_at=_timestamp(finished_at),
            obligations=obligations,
            read_unavailable=read_unavailable,
        )
        with self._lock:
            records, passes = self._read()
            passes.append(entry)
            self._save(records, passes)
        return entry

    def get(
        self, allocation_id: str, creditor_agent_id: str,
    ) -> Optional[DelegatedRefundObligation]:
        with self._lock:
            return self._read()[0].get(_record_id(allocation_id, creditor_agent_id))

    def obligations(self) -> list[DelegatedRefundObligation]:
        """Every unsettled obligation."""
        with self._lock:
            return list(self._read()[0].values())

    def open_for_creditor(self, creditor_agent_id: str) -> list[DelegatedRefundObligation]:
        """Every unsettled obligation owed to ``creditor_agent_id``."""
        return [
            record for record in self.obligations()
            if record.creditor_agent_id == creditor_agent_id
        ]

    def open_for_creditor_name(self, creditor_name: str) -> list[DelegatedRefundObligation]:
        """Every unsettled obligation owed to the creditor routed as ``creditor_name``."""
        folded = creditor_name.casefold()
        return [
            record for record in self.obligations()
            if record.creditor_name and record.creditor_name.casefold() == folded
        ]

    def report(self, now: Optional[datetime] = None) -> dict[str, object]:
        """The single programmatic read of what is owed (ct-4328-3 (6), C3, C8).

        One read of the store returns: for every deferral reason, zero-count
        reasons included, how many obligations carry it and the age of the
        oldest (the C9 age: since that obligation was first deferred); the
        count of every operator_conflict_hold source tag, zero counts
        included; the (f) occurrences of each recent pass; and every
        unsettled obligation. Health and every operator surface read this.
        """
        now = now or utc_now()
        with self._lock:
            records, passes = self._read()
        reasons: dict[str, dict[str, object]] = {
            reason: {"count": 0, "oldest_age_seconds": None} for reason in DEFERRAL_REASONS
        }
        sources: dict[str, int] = {source: 0 for source in HOLD_SOURCES}
        listed = []
        not_deferred = 0
        for record in records.values():
            age = (
                (now - _parse_timestamp(record.first_deferred_at)).total_seconds()
                if record.first_deferred_at is not None
                else None
            )
            if record.state == STATE_DEFERRED:
                entry = reasons[record.reason]
                entry["count"] += 1
                oldest = entry["oldest_age_seconds"]
                if oldest is None or age > oldest:
                    entry["oldest_age_seconds"] = age
                if record.is_operator_hold:
                    sources[record.source] += 1
            else:
                not_deferred += 1
            listed.append({
                "allocation_id": record.allocation_id,
                "creditor_agent_id": record.creditor_agent_id,
                "creditor_did": record.creditor_did,
                "creditor_name": record.creditor_name,
                "debtor_name": record.debtor_name,
                "amount": record.amount,
                "currency": record.currency,
                "state": record.state,
                "reason": record.reason,
                "source": record.source,
                "age_seconds": age,
                "read_unavailable_streak": record.read_unavailable_streak,
                # What the wallet said, for the operator deciding a hold.
                "detail": record.detail,
            })
        return {
            "open_obligations": len(records),
            "not_deferred": not_deferred,
            "reasons": reasons,
            "hold_sources": sources,
            "passes": [asdict(entry) for entry in passes],
            "obligations": listed,
        }
