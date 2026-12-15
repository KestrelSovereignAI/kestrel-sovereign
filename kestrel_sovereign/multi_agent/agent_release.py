"""One gate for every irreversible release of a stopped agent's resources.

An agent's shutdown can end while the worker its storage close started is
still in the native close (#4000). Until that storage lets go, nothing that
cannot be undone may be released for that agent (#4328). There are four such
releases, and each asks :meth:`AgentResourceReleases.release_agent_resources`
first:

* ``delegated_refund``: the refund of its delegated budget, settled as a
  durable obligation to its original creditor (``spawn.delegated_obligations``);
* ``runtime_offboarding``: the secure removal of its runtime namespace;
* ``quarantine_release``: the end of its quarantine reservation once its
  quarantined shutdown has finished, which lets the same name be admitted;
* ``reopen``: admitting the same name again, which reopens its databases.

A new host lifespan, the fifth door to the same databases, asks
:attr:`AgentResourceReleases.pending`.

The owner retains a :class:`StorageRetirementHandle` for the agent when it
starts the agent's shutdown, before anything is released, and never the agent
itself. The gate reads the handle live. While the handle holds, the release is
refused: it is recorded **held** with its reason, counted, and an
:class:`AgentReleaseHeld` is returned. That is not a failure. Nothing runs a
held release later on its own: there is no deferred runner (#4328 PR-A2). A
later attempt of the same release asks the gate again, and once the storage
has let go it is admitted and its hold record cleared.

A new lifespan is refused only on live facts (rv-4328-18 B2): a retained
handle that still holds, or a release this gate admitted whose irreversible
work has not finished (the **in-flight** marker, PR-A1's meaning of
``taken``). Held records are history, never a reason to refuse one: a held
refund is a durable obligation that carries into the next lifespan.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

from kestrel_sovereign.storage.retirement import (
    HOLD_REASONS,
    StorageRetirementHandle,
)

logger = logging.getLogger(__name__)

#: The delegated-budget refund owed to the agent's creditor.
RELEASE_DELEGATED_REFUND = "delegated_refund"
#: The secure removal of the agent's runtime namespace.
RELEASE_RUNTIME_OFFBOARDING = "runtime_offboarding"
#: The end of the agent's quarantine reservation.
RELEASE_QUARANTINE = "quarantine_release"
#: Admitting the agent's name again, which reopens its databases.
RELEASE_REOPEN = "reopen"

RELEASE_KINDS: tuple[str, ...] = (
    RELEASE_DELEGATED_REFUND,
    RELEASE_RUNTIME_OFFBOARDING,
    RELEASE_QUARANTINE,
    RELEASE_REOPEN,
)

#: What admitting one release also ends: once the name is admitted again,
#: its quarantine reservation is over too.
_CLEARS: dict[str, tuple[str, ...]] = {
    RELEASE_REOPEN: (RELEASE_REOPEN, RELEASE_QUARANTINE),
}

#: Printed and logged when a process ends while something is not released.
NOT_YET_RELEASED = "not yet released"


@dataclass(frozen=True)
class AgentReleaseHeld:
    """A release refused because the agent's storage has not let go.

    Not a failure of the caller. It is recorded, counted by ``reason``, and
    never run automatically; a later attempt of the same release asks again.
    """

    agent_name: str
    kind: str
    reason: str

    def to_payload(self) -> dict[str, str]:
        return {"agent_name": self.agent_name, "kind": self.kind, "reason": self.reason}


@dataclass(frozen=True)
class AgentReleaseAdmitted:
    """A release the gate admitted now."""

    agent_name: str
    kind: str


class AgentResourceReleases:
    """The retained storage handles of stopped agents, and the gate on them.

    Owned by the agent manager in a fleet host (and by the manager a
    standalone root's Spawn feature owns for its spawn tree), and by the
    server for a standalone root itself, whose only release is a new lifespan.
    """

    def __init__(self) -> None:
        self._handles: dict[str, tuple[str, StorageRetirementHandle]] = {}
        self._held: dict[tuple[str, str], AgentReleaseHeld] = {}
        self._in_flight: dict[int, tuple[str, str]] = {}
        self._next_in_flight = 0

    @staticmethod
    def _key(name: str) -> str:
        return name.casefold()

    def retain(self, name: str, handle: Optional[StorageRetirementHandle]) -> None:
        """Keep ``handle`` for ``name`` until its storage has let go.

        Called when the agent's shutdown starts, before anything of it is
        released. A second handle for the same name (the quarantine handoff
        of the same shutdown) is asked as well. Handles already let go are
        dropped first, so the store holds only storage still letting go and
        a long-lived fleet does not keep each removed agent's database.
        """
        if handle is None:
            return
        self.retiring()
        key = self._key(name)
        retained = self._handles.get(key)
        if retained is None:
            self._handles[key] = (name, handle)
        else:
            retained[1].include(handle)

    def hold_reason(self, name: str) -> Optional[str]:
        """Why ``name``'s storage has not let go, read live; None once it has.

        A handle found let go is dropped: a stopped agent's storage never
        holds again.
        """
        key = self._key(name)
        retained = self._handles.get(key)
        if retained is None:
            return None
        reason = retained[1].hold_reason
        if reason is None:
            self._handles.pop(key, None)
        return reason

    def reserves(self, name: str) -> bool:
        """Whether ``name``'s storage has not let go, so it may not reopen."""
        return self.hold_reason(name) is not None

    def release_agent_resources(
        self, name: str, kind: str,
    ) -> AgentResourcesOutcome:
        """Admit release ``kind`` of ``name`` now, or record it held.

        Synchronous, with no await, so the decision is read at the moment the
        caller acts on it. A held release is recorded once per ``(name,
        kind)`` with its reason and logged; it is never run automatically. An
        admitted release clears that release's earlier hold.
        """
        if kind not in RELEASE_KINDS:
            raise ValueError(f"unknown agent release {kind!r}")
        reason = self.hold_reason(name)
        if reason is not None:
            held = AgentReleaseHeld(agent_name=name, kind=kind, reason=reason)
            self._held[(self._key(name), kind)] = held
            logger.warning(
                "Release %s of agent %r is held: its storage has not let go "
                "(%s); it is not released until it is attempted again after "
                "the storage lets go",
                kind, name, reason,
            )
            return held
        for cleared in _CLEARS.get(kind, (kind,)):
            self._held.pop((self._key(name), cleared), None)
        return AgentReleaseAdmitted(agent_name=name, kind=kind)

    @contextmanager
    def releasing(self, name: str, kind: str) -> Iterator[AgentResourcesOutcome]:
        """Ask the gate; while an admitted release runs, mark it in flight.

        The body performs the irreversible work only when it is given an
        :class:`AgentReleaseAdmitted`. Until the body exits, however it exits,
        the release counts in :attr:`pending`, so no new lifespan starts under
        it.
        """
        outcome = self.release_agent_resources(name, kind)
        if isinstance(outcome, AgentReleaseHeld):
            yield outcome
            return
        self._next_in_flight += 1
        token = self._next_in_flight
        self._in_flight[token] = (name, kind)
        try:
            yield outcome
        finally:
            self._in_flight.pop(token, None)

    def retiring(self) -> dict[str, str]:
        """Every stopped agent whose storage has not let go, with its reason."""
        found: dict[str, str] = {}
        for key, (name, _handle) in list(self._handles.items()):
            reason = self.hold_reason(name)
            if reason is not None:
                found[name] = reason
        return found

    def in_flight(self) -> list[tuple[str, str]]:
        """Every admitted release whose irreversible work has not finished."""
        return list(self._in_flight.values())

    @property
    def pending(self) -> bool:
        """The new-lifespan question, on live facts only (rv-4328-18 B2).

        True while a retained handle holds or an admitted release is in
        flight. A held or failed release is history and never counts.
        """
        return bool(self.retiring()) or bool(self._in_flight)

    def held(self) -> list[AgentReleaseHeld]:
        """Every release refused while its storage had not let go."""
        return list(self._held.values())

    def held_release(self, name: str, kind: str) -> Optional[AgentReleaseHeld]:
        """The hold of release ``kind`` of ``name``, if its last attempt was held."""
        return self._held.get((self._key(name), kind))

    def held_counts(self) -> dict[str, int]:
        """How many releases are held, by reason (zero counts included)."""
        counts = {reason: 0 for reason in HOLD_REASONS}
        for held in self._held.values():
            counts[held.reason] = counts.get(held.reason, 0) + 1
        return counts

    def report(self) -> dict[str, object]:
        """What is not yet released: holds by reason, retiring storage, in flight."""
        retiring = self.retiring()
        unsettled = {reason: 0 for reason in HOLD_REASONS}
        for reason in retiring.values():
            unsettled[reason] = unsettled.get(reason, 0) + 1
        return {
            "held": self.held_counts(),
            "held_releases": [held.to_payload() for held in self._held.values()],
            "retiring": unsettled,
            "retiring_agents": retiring,
            "in_flight": [
                {"agent_name": name, "kind": kind} for name, kind in self._in_flight.values()
            ],
        }


AgentResourcesOutcome = AgentReleaseAdmitted | AgentReleaseHeld


def standalone_spawn_manager_of(agent: object) -> Optional[object]:
    """The manager a standalone root's Spawn feature owns for its spawn tree.

    A standalone root's descendants, their retained storage handles and their
    held releases live in that manager, never on the server. Every standalone
    shutdown path (the server's and ``complete_bound_agent_shutdown``, which
    ``kestrel shell`` and ``python -m kestrel_sovereign.main`` finish with)
    asks the root for it here. None when the root has no Spawn feature or
    never built a spawn tree.
    """
    get_feature = getattr(agent, "get_feature", None)
    spawn = get_feature("SpawnFeature") if callable(get_feature) else None
    manager_of = getattr(spawn, "standalone_spawn_manager", None)
    return manager_of() if callable(manager_of) else None


def release_reports(*owners: object) -> list[dict[str, object]]:
    """The :meth:`AgentResourceReleases.report` of each owner that has one.

    ``owners`` are agent managers (``agent_release_report``), release gates
    (``report``) or None, which is skipped.
    """
    reports = []
    for owner in owners:
        if owner is None:
            continue
        report = getattr(owner, "agent_release_report", None) or getattr(
            owner, "report", None,
        )
        if callable(report):
            result = report()
            if isinstance(result, dict):
                reports.append(result)
    return reports


def not_yet_released_summary(reports: list[dict[str, object]]) -> Optional[str]:
    """One line naming what is not yet released by reason, or None.

    ``reports`` are :meth:`AgentResourceReleases.report` results. The line
    counts held releases and stopped agents whose storage has not let go, by
    reason, so a process that ends with any of them says so (#4328 case 5).
    """
    held: dict[str, int] = {}
    retiring: dict[str, int] = {}
    for report in reports:
        for reason, count in dict(report.get("held") or {}).items():
            held[reason] = held.get(reason, 0) + int(count)
        for reason, count in dict(report.get("retiring") or {}).items():
            retiring[reason] = retiring.get(reason, 0) + int(count)
    held_total, retiring_total = sum(held.values()), sum(retiring.values())
    if not held_total and not retiring_total:
        return None

    def by_reason(counts: dict[str, int]) -> str:
        return ", ".join(f"{reason}: {count}" for reason, count in counts.items() if count)

    parts = []
    if retiring_total:
        parts.append(
            f"{retiring_total} agent storage(s) still retiring ({by_reason(retiring)})"
        )
    if held_total:
        parts.append(f"{held_total} release(s) held ({by_reason(held)})")
    return f"Agent resources {NOT_YET_RELEASED}: " + "; ".join(parts) + "."
