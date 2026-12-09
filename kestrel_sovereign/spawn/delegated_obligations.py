"""The host's durable pointer to every unsettled delegated refund (#4328).

A spawned child's unspent budget is owed back to its creditor: the parent
whose wallet reserved the allocation. Exactly-once payment is the creditor
wallet's own guarantee (it credits and marks the allocation released in one
transaction keyed by the allocation, see ``delegated_wallet``). What the host
keeps here is the pointer that makes the debt visible and settleable after a
crash: one record per ``(allocation_id, creditor agent_id)``, recording the
allocation, the creditor's DID, the amount and the currency (rv-4328-4).

The record is committed before the in-memory ``_child_budgets`` hold is
dropped, and before any refund call is made. It is marked settled only after
the creditor wallet's status read confirms the allocation released, with the
same amount and currency. A refund that cannot settle is kept, never
re-targeted to another wallet, with its state and reason, and every open
record is reported in health (C3).

States:

* ``deferred``: not settled yet, and nothing core does now will settle it.
  Its ``reason`` says why: ``storage_retiring`` (the debtor's storage has
  not let go; its release runs once it has, and then fixes ``amount``) or
  ``requires_child_fencing_release`` (a durable child; drained by #4328
  PR-B);
* ``open``: ``amount`` is fixed and settlement is in progress. After a crash
  it is the one state a retry may settle;
* ``held``: an operator must decide (``release_conflict``,
  ``release_rejected``, ``status_unknown``, ``release_unconfirmed``,
  ``settlement_capability_missing``, ``creditor_unavailable``). Never retried
  automatically.

A settled record is removed from the file.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from kestrel_sovereign.spawn.durable_json import write_json_atomically

DELEGATED_OBLIGATIONS_FILENAME = ".kestrel-delegated-obligations.json"
_STORE_VERSION = 1

STATE_DEFERRED = "deferred"
STATE_OPEN = "open"
STATE_HELD = "held"
_STATES = frozenset({STATE_DEFERRED, STATE_OPEN, STATE_HELD})

#: The debtor's storage has not let go; its release fixes the amount later.
REASON_STORAGE_RETIRING = "storage_retiring"
#: The creditor agent is not live with the wallet that reserved the hold.
HOLD_CREDITOR_UNAVAILABLE = "creditor_unavailable"


class DelegatedObligationStoreError(RuntimeError):
    """The obligation file cannot be read: no obligation may be assumed absent."""


class DelegatedRefundHeld(RuntimeError):
    """A delegated refund an operator must settle; it is never retried.

    Its obligation stays recorded with the reason, and is reported in health.
    """

    def __init__(self, obligation: "DelegatedRefundObligation") -> None:
        super().__init__(
            f"Delegated refund of allocation {obligation.allocation_id} to "
            f"{obligation.creditor_did} is held ({obligation.reason}): "
            f"{obligation.detail}"
        )
        self.obligation = obligation
        self.reason = obligation.reason


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    detail: str = ""
    created_at: str = ""
    updated_at: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return (self.allocation_id, self.creditor_agent_id)

    def to_payload(self) -> dict[str, object]:
        if self.state not in _STATES:
            raise ValueError(f"unknown delegated obligation state {self.state!r}")
        if not self.allocation_id or not self.creditor_agent_id:
            raise ValueError("a delegated obligation needs its allocation and creditor")
        return asdict(self)

    @classmethod
    def from_payload(cls, payload: object) -> "DelegatedRefundObligation":
        if not isinstance(payload, dict):
            raise DelegatedObligationStoreError("delegated obligation record is not an object")
        try:
            record = cls(**payload)
            # An unknown state or an empty key is as malformed as a missing
            # field: every reader of the file sees one store error.
            record.to_payload()
        except (TypeError, ValueError) as error:
            raise DelegatedObligationStoreError(
                f"delegated obligation record is malformed: {error}"
            ) from error
        return record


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

    def _read(self) -> dict[str, DelegatedRefundObligation]:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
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
        if not isinstance(records, list):
            raise DelegatedObligationStoreError(
                f"delegated obligations at {self.path} are malformed"
            )
        result: dict[str, DelegatedRefundObligation] = {}
        for payload in records:
            record = DelegatedRefundObligation.from_payload(payload)
            result[_record_id(*record.key)] = record
        return result

    def _save(self, records: dict[str, DelegatedRefundObligation]) -> None:
        write_json_atomically(
            self.path,
            {
                "version": _STORE_VERSION,
                "obligations": [
                    records[record_id].to_payload() for record_id in sorted(records)
                ],
            },
        )

    def record(self, obligation: DelegatedRefundObligation) -> DelegatedRefundObligation:
        """Commit ``obligation``, replacing the record with its key."""
        with self._lock:
            records = self._read()
            record_id = _record_id(*obligation.key)
            existing = records.get(record_id)
            obligation = replace(
                obligation,
                created_at=(existing.created_at if existing else "") or obligation.created_at or _now(),
                updated_at=_now(),
            )
            records[record_id] = obligation
            self._save(records)
            return obligation

    def settle(self, allocation_id: str, creditor_agent_id: str) -> None:
        """Mark one obligation settled: its record is removed, durably."""
        with self._lock:
            records = self._read()
            if records.pop(_record_id(allocation_id, creditor_agent_id), None) is not None:
                self._save(records)

    def get(
        self, allocation_id: str, creditor_agent_id: str,
    ) -> Optional[DelegatedRefundObligation]:
        with self._lock:
            return self._read().get(_record_id(allocation_id, creditor_agent_id))

    def obligations(self) -> list[DelegatedRefundObligation]:
        """Every unsettled obligation."""
        with self._lock:
            return list(self._read().values())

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

    def open_for_debtor(self, debtor_did: str) -> list[DelegatedRefundObligation]:
        """Every unsettled obligation a child (by DID) still owes."""
        return [
            record for record in self.obligations()
            if record.debtor_did == debtor_did
        ]

    def health(self) -> dict[str, object]:
        """Counts an operator reads: by state, and by reason."""
        records = self.obligations()
        by_state: dict[str, int] = {}
        by_reason: dict[str, int] = {}
        for record in records:
            by_state[record.state] = by_state.get(record.state, 0) + 1
            if record.reason:
                by_reason[record.reason] = by_reason.get(record.reason, 0) + 1
        return {
            "open_obligations": len(records),
            "by_state": by_state,
            "by_reason": by_reason,
            "obligations": [
                {
                    "allocation_id": record.allocation_id,
                    "creditor_did": record.creditor_did,
                    "creditor_name": record.creditor_name,
                    "debtor_name": record.debtor_name,
                    "amount": record.amount,
                    "currency": record.currency,
                    "state": record.state,
                    "reason": record.reason,
                    # What the wallet said, for the operator deciding a hold.
                    "detail": record.detail,
                }
                for record in records
            ],
        }
