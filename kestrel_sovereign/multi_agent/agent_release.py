"""One gate for every irreversible release of a stopped agent's resources.

An agent's shutdown can complete DEGRADED while the worker its storage close
started is still in the native close (#4000). Until that storage lets go,
nothing that cannot be undone may be released for that agent (#4328):

* the refund of its delegated budget, settled as a durable obligation to its
  original creditor (see ``spawn.delegated_obligations``), then reconciling
  ``_child_budgets`` with its mandate and parent edge;
* the secure removal of its runtime namespace, by any of the three paths;
* the end of its quarantine reservation, which lets the same name be
  admitted again and its databases reopen;
* a new host lifespan.

Every one of those goes through :meth:`AgentResourceReleases.release_agent_resources`.
The owner retains a :class:`StorageRetirementHandle` for the agent when it
starts the agent's shutdown, before it admits anything, and never the agent
itself. The gate reads the handle's live state (rv-4328-1/-2):

* ``retiring``: the release is registered on the handle and a typed
  :class:`AgentReleaseDeferred` is returned, which is not a failure. When the
  handle stops retiring, the whole registered release runs exactly once.
  Nothing polls for that: one runner per agent awaits the handle;
* ``not retiring`` (retired, or the close never started): the release is
  admitted now;
* ``failed`` (the close failed and can never confirm the storage released):
  nothing is released. The release stays registered and the name reserved,
  a :class:`StorageRetirementFailed` is recorded, named and counted, and only
  :meth:`AgentResourceReleases.release_after_failed_retirement` (an
  operator's decision) runs it. Nothing waits on such a handle.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from kestrel_sovereign.storage.retirement import (
    StorageRetirementHandle,
    StorageRetirementState,
)

logger = logging.getLogger(__name__)

#: Why a release is not admitted now. Each one is a reason an operator sees.
DEFERRED_STORAGE_RETIRING = "storage_retiring"
DEFERRED_RELEASE_RUNNING = "deferred_release_running"
DEFERRED_RELEASE_REGISTERED = "deferred_release_registered"
HELD_STORAGE_CLOSE_FAILED = "storage_close_failed"


class StorageRetirementFailed(RuntimeError):
    """An agent's storage close failed: nothing of it is released (#4328).

    The release stays registered and the agent's name reserved until an
    operator releases it with ``release_after_failed_retirement``.
    """

    def __init__(self, agent_name: str) -> None:
        super().__init__(
            f"Agent '{agent_name}' storage close failed: its retirement can "
            "never be confirmed, so none of its resources are released until "
            "an operator releases them"
        )
        self.agent_name = agent_name


@dataclass(frozen=True)
class DeferredReleaseFailure:
    """A deferred release's failure, kept only while the record that owns it is.

    A deferred release has no caller to raise to, so its failure is kept for
    whoever lets the owner go, and is reported in health. It is not a record
    of its own: ``record`` names the one record an operator clears it by (an
    unsafe refund or cleanup record they acknowledge, a failed storage close
    they release), and ``outstanding`` reads that record live. Clearing the
    record clears this failure, so an owner kept for it is never kept for
    good (#4328).
    """

    error: BaseException
    agent_name: str
    record: str
    outstanding: Callable[[], bool]


@dataclass(frozen=True)
class RuntimeNamespaceRelease:
    """The secure removal of one agent's hosted runtime namespace.

    It names its target either through the loaded ``agent``, only until it
    is admitted or deferred, or through the exact ``(scope, owner,
    legacy_root)`` the removal deletes. A deferred removal never keeps the
    agent: :meth:`detached` reads that target from it first.
    """

    agent_name: str
    agent_id: str
    runtime_path: Optional[Path] = None
    retire_persistent_registration: bool = False
    #: Registered for the terminal drain to join (an administrative removal),
    #: rather than owned and joined by a reaper or a deferred release.
    registered: bool = True
    agent: Any = None
    scope: Any = None
    owner: Optional[str] = None
    legacy_root: Optional[Path] = None
    #: Why the target could not be read from the agent, raised by the removal.
    target_error: Optional[BaseException] = None

    def detached(self) -> "RuntimeNamespaceRelease":
        """This removal, owned by a deferred release, with no agent kept."""
        if self.agent is None:
            return replace(self, registered=False)
        from kestrel_sovereign.features.isolated_runtime import (
            agent_runtime_namespace_removal,
        )

        try:
            scope, owner, legacy_root = agent_runtime_namespace_removal(self.agent)
        except Exception as error:
            return replace(self, agent=None, registered=False, target_error=error)
        return replace(
            self, agent=None, registered=False,
            scope=scope, owner=owner, legacy_root=legacy_root,
        )


@dataclass(frozen=True)
class AgentRelease:
    """What to release for one agent: its delegated budget, its runtime."""

    refund: bool = False
    runtime: Optional[RuntimeNamespaceRelease] = None
    #: The refund is registered as an ordinary release for the terminal drain
    #: to join, rather than owned and joined by its caller (a spawn rollback,
    #: which the drain itself joins). An owned refund is admitted while that
    #: drain is sealed and leaves no ordinary-release evidence behind.
    refund_registered: bool = True

    @property
    def empty(self) -> bool:
        return not self.refund and self.runtime is None

    def merged(self, other: "AgentRelease") -> "AgentRelease":
        """Both releases. A runtime removal already registered stands.

        The refund is owned by a caller only when every refund merged is.
        """
        return AgentRelease(
            refund=self.refund or other.refund,
            runtime=self.runtime if self.runtime is not None else other.runtime,
            refund_registered=all(
                release.refund_registered
                for release in (self, other) if release.refund
            ),
        )

    def detached(self) -> "AgentRelease":
        """This release, owned by the deferred runner instead of its caller.

        The runner joins it and has no caller to report to, so its refund is
        registered as an ordinary release, whose completion observer keeps
        any failure; the runner admits it only while the drain is unsealed.
        """
        detached = self if self.refund_registered else replace(
            self, refund_registered=True,
        )
        if detached.runtime is None:
            return detached
        return replace(detached, runtime=detached.runtime.detached())


@dataclass(frozen=True)
class AgentReleaseDeferred:
    """A release not admitted now; it stays registered for the agent (#4328).

    Not a failure of the caller: while ``held`` is False it runs, whole and
    once, when the agent's storage handle stops retiring. A ``held`` release
    (the storage close failed) runs only when an operator releases it. Either
    way the agent's name stays reserved until it has run.
    """

    agent_name: str
    reason: str
    held: bool = False


@dataclass(frozen=True)
class AgentResourcesReleased:
    """A release admitted now; ``admission`` is the owner's admitted work."""

    agent_name: str
    admission: Any = None


class AgentReleaseOwner(Protocol):
    """What :class:`AgentResourceReleases` needs from the owner of releases."""

    def _admit_agent_release(self, name: str, release: AgentRelease) -> Any:
        """Admit ``release`` now, synchronously; return the admitted work."""

    def _agent_release_deferred(
        self, name: str, release: AgentRelease, reason: str,
    ) -> None:
        """Record durably what was registered (a deferred refund's obligation)."""

    async def _settle_agent_release(
        self, name: str, admission: Any,
    ) -> list[DeferredReleaseFailure]:
        """Join admitted work; return its failures, each linked to the
        record that already owns it."""

    async def _agent_release_ready(self) -> None:
        """Return once the owner can admit a release again."""

    def _agent_release_admissible(self) -> bool:
        """Whether a release may be admitted now, under the owner's lock."""

    def _agent_release_lock(self) -> asyncio.Lock:
        """The lock an admission runs under."""

    async def _agent_released(self, name: str) -> None:
        """Run after a deferred release of ``name`` has finished."""


@dataclass
class _RetainedAgentStorage:
    name: str
    agent_id: Optional[str]
    handle: Optional[StorageRetirementHandle]
    #: A release registered while deferred, waiting for the handle.
    release: Optional[AgentRelease] = None
    runner: Optional[asyncio.Task] = None
    #: True while the runner itself admits the release it took.
    admitting: bool = False
    #: The release the runner took and is running now.
    taken: Optional[AgentRelease] = None
    #: The storage close failed; the release waits for an operator.
    failure: Optional[StorageRetirementFailed] = None
    #: An operator released a failed retirement: the handle is not asked.
    operator_released: bool = False

    @property
    def running(self) -> bool:
        return self.runner is not None and not self.runner.done()

    @property
    def outstanding(self) -> Optional[AgentRelease]:
        """Everything registered for this agent and not yet finished."""
        taken = self.taken if self.running else None
        if taken is None:
            return self.release
        return taken if self.release is None else taken.merged(self.release)

    def storage_state(self) -> StorageRetirementState:
        if self.operator_released or self.handle is None:
            return StorageRetirementState.NOT_RETIRING
        return self.handle.state

    @property
    def unsettled(self) -> bool:
        """Whether this agent still has a release, or storage, outstanding."""
        return (
            self.release is not None
            or self.running
            or self.storage_state() is not StorageRetirementState.NOT_RETIRING
        )


class AgentResourceReleases:
    """The retained storage handles of stopped agents, and their releases.

    Owned by the agent manager in a fleet host, and by the server in the
    standalone topology, where its only release is a new lifespan.
    """

    def __init__(self, owner: Optional[AgentReleaseOwner] = None) -> None:
        self._owner = owner
        self._entries: dict[str, _RetainedAgentStorage] = {}
        #: Failures of releases that ran after being deferred, and every
        #: failed storage close, kept for whoever lets this owner go while
        #: the record that owns each is outstanding.
        self._failures: list[DeferredReleaseFailure] = []

    def outstanding_failures(self) -> list[DeferredReleaseFailure]:
        """Every kept failure whose owning record is still outstanding.

        A failure whose record was cleared (acknowledged, resolved or
        released by an operator) is let go here.
        """
        self._failures[:] = [
            failure for failure in self._failures if failure.outstanding()
        ]
        return list(self._failures)

    @property
    def deferred_release_failures(self) -> list[BaseException]:
        """The errors of :meth:`outstanding_failures`."""
        return [failure.error for failure in self.outstanding_failures()]

    @staticmethod
    def _key(name: str) -> str:
        return name.casefold()

    def retain(
        self, name: str, handle: Optional[StorageRetirementHandle], *,
        agent_id: Optional[str] = None,
    ) -> None:
        """Keep ``handle`` for ``name`` until its release has been admitted.

        Called when the agent's shutdown starts, before anything is released.
        A second handle for the same name (the quarantine handoff's shutdown)
        is waited for as well.
        """
        if handle is None:
            return
        key = self._key(name)
        entry = self._entries.get(key)
        if entry is None:
            self._entries[key] = _RetainedAgentStorage(
                name=name, agent_id=agent_id, handle=handle,
            )
            return
        if entry.handle is None:
            entry.handle = handle
        else:
            entry.handle.include(handle)
        if entry.agent_id is None:
            entry.agent_id = agent_id

    def reserves(self, name: str) -> bool:
        """Whether ``name`` may not be admitted again: its storage has not let
        go, its close failed, or a release of it is registered or running."""
        entry = self._entries.get(self._key(name))
        return entry is not None and entry.unsettled

    def deferred(self, name: str) -> bool:
        """Whether a release of ``name`` is registered on its handle."""
        entry = self._entries.get(self._key(name))
        return entry is not None and entry.outstanding is not None

    def deferred_refund(self, name: str) -> bool:
        """Whether ``name``'s delegated budget refund is registered on its handle."""
        entry = self._entries.get(self._key(name))
        outstanding = entry.outstanding if entry is not None else None
        return outstanding is not None and outstanding.refund

    def deferred_runtime_removal(self, name: str) -> bool:
        """Whether ``name``'s runtime removal is registered on its handle."""
        entry = self._entries.get(self._key(name))
        outstanding = entry.outstanding if entry is not None else None
        return outstanding is not None and outstanding.runtime is not None

    def deferred_names(self) -> list[str]:
        """Every agent whose release is registered and not yet run."""
        return [
            entry.name for entry in self._entries.values()
            if entry.outstanding is not None
        ]

    def failed_retirements(self) -> list[str]:
        """Every agent whose storage close failed and is not yet released.

        Read live, so a close that failed before any release was registered
        is named here too.
        """
        return [
            entry.name for entry in self._entries.values()
            if entry.storage_state() is StorageRetirementState.FAILED
        ]

    def resume_deferred_releases(self) -> None:
        """Re-arm every registered release whose runner ended without it.

        A runner ends that way only when its event loop ended first. A
        release held because its close failed is not re-armed: only an
        operator releases it.
        """
        for entry in self._entries.values():
            if (
                entry.release is not None
                and not entry.running
                and entry.storage_state() is not StorageRetirementState.FAILED
            ):
                self._arm(entry)

    @property
    def pending(self) -> bool:
        """Whether any agent's storage or release is still outstanding.

        A failed retirement counts: nothing of that agent is released, its
        databases included, until an operator releases it.
        """
        return any(entry.unsettled for entry in self._entries.values())

    def _deferral(
        self, entry: Optional[_RetainedAgentStorage],
    ) -> Optional[tuple[str, bool]]:
        """Why a release of ``entry``'s agent is not admitted now, if it is not."""
        if entry is None:
            return None
        if entry.running and not entry.admitting:
            return DEFERRED_RELEASE_RUNNING, False
        state = entry.storage_state()
        if state is StorageRetirementState.FAILED:
            return HELD_STORAGE_CLOSE_FAILED, True
        if entry.release is not None and not entry.admitting:
            # Registered earlier and not yet run: it runs, whole, first.
            return DEFERRED_RELEASE_REGISTERED, False
        if entry.handle is not None and not entry.operator_released and entry.handle.retiring:
            return DEFERRED_STORAGE_RETIRING, False
        return None

    def release_agent_resources(
        self, name: str, release: AgentRelease = AgentRelease(), *,
        agent_id: Optional[str] = None,
    ) -> AgentResourcesReleased | AgentReleaseDeferred:
        """Release ``name``'s resources now, or register them on its handle.

        The only way any of them is released (see the module docstring).
        Synchronous, with no await, so the decision and the admission are
        one step: the owner calls it under its own lock, from a done
        callback, or from the task that owns the work, and joins the
        admitted work itself. An empty ``release`` asks only to let the name
        go.
        """
        key = self._key(name)
        entry = self._entries.get(key)
        deferral = self._deferral(entry)
        if deferral is not None:
            assert entry is not None
            reason, held = deferral
            detached = release.detached()
            entry.release = (
                detached if entry.release is None else entry.release.merged(detached)
            )
            # Arm the runner (or record the hold) before the owner's durable
            # record of the deferral: a write that fails then leaves the
            # release registered with a runner that will run it, and raises.
            if held:
                self._hold_failed(entry)
            else:
                self._arm(entry)
                logger.warning(
                    "Release of agent %r deferred until its storage lets go: %s",
                    name, reason,
                )
            if not release.empty and self._owner is not None:
                self._owner._agent_release_deferred(entry.name, release, reason)
            return AgentReleaseDeferred(agent_name=name, reason=reason, held=held)
        admission = (
            self._owner._admit_agent_release(name, release)
            if self._owner is not None and not release.empty
            else None
        )
        if entry is not None and not entry.running and entry.release is None:
            # The storage has let go and nothing is left registered: the
            # name may be admitted again.
            self._entries.pop(key, None)
        return AgentResourcesReleased(agent_name=name, admission=admission)

    def release_after_failed_retirement(self, name: str) -> bool:
        """An operator releases ``name`` although its storage close failed.

        Its registered release then runs, whole and once, without asking the
        handle again, and the name is let go. Returns False when ``name``
        has no failed retirement to release.
        """
        entry = self._entries.get(self._key(name))
        if entry is None or entry.storage_state() is not StorageRetirementState.FAILED:
            return False
        # The failure this entry's close recorded is owned by this entry: it
        # is no longer outstanding once the operator has released it, under
        # whatever case they named the agent.
        entry.operator_released = True
        logger.warning(
            "Operator released agent %r after its storage close failed; its "
            "registered release now runs", entry.name,
        )
        if entry.release is None:
            self._entries.pop(self._key(name), None)
        else:
            self._arm(entry)
        return True

    def _hold_failed(self, entry: _RetainedAgentStorage) -> None:
        """Record, once, that ``entry``'s storage close failed."""
        if entry.failure is not None:
            return
        entry.failure = StorageRetirementFailed(entry.name)
        self._failures.append(DeferredReleaseFailure(
            error=entry.failure,
            agent_name=entry.name,
            record=f"failed_storage_close:{entry.name}",
            outstanding=lambda: not entry.operator_released,
        ))
        logger.error(
            "Agent %r storage close failed; none of its resources are "
            "released until an operator releases them", entry.name,
        )

    async def join_ready_releases(self) -> list[BaseException]:
        """Join every deferred release whose storage is no longer retiring.

        A release still waiting on storage that is retiring is not waited
        for, nor is one held because its close failed. Returns the failures
        of the releases joined, which their owner has already recorded.
        """
        # By identity: a failure pruned meanwhile cannot make a new one look
        # already observed.
        observed = list(self._failures)
        while True:
            admissible = self._owner is None or self._owner._agent_release_admissible()
            ready = [
                entry.runner
                for entry in self._entries.values()
                if admissible
                and entry.running
                and entry.storage_state() is StorageRetirementState.NOT_RETIRING
            ]
            if not ready:
                return [
                    failure.error for failure in self._failures
                    if all(failure is not known for known in observed)
                ]
            await asyncio.wait(ready)

    def _arm(self, entry: _RetainedAgentStorage) -> None:
        if entry.running:
            return
        runner = asyncio.get_running_loop().create_task(
            self._run_deferred_release(entry),
            name=f"agent_release_after_storage_retirement:{entry.name}",
        )
        runner.add_done_callback(self._observe_runner)
        entry.runner = runner

    @staticmethod
    def _observe_runner(runner: asyncio.Task) -> None:
        if runner.cancelled():
            return
        error = runner.exception()
        if error is not None:
            logger.error(
                "A deferred agent release ended without completing",
                exc_info=(type(error), error, error.__traceback__),
            )

    async def _run_deferred_release(self, entry: _RetainedAgentStorage) -> None:
        """Run ``entry``'s whole registered release once its handle completes."""
        key = self._key(entry.name)
        while True:
            if entry.handle is not None and not entry.operator_released:
                state = await entry.handle.wait()
                if state is StorageRetirementState.FAILED and not entry.operator_released:
                    # Nothing is released and nothing waits: an operator
                    # decides (rv-4328-2).
                    self._hold_failed(entry)
                    return
            if self._owner is not None:
                await self._owner._agent_release_ready()
            lock = self._owner._agent_release_lock() if self._owner is not None else None
            if lock is not None:
                await lock.acquire()
            try:
                if entry.storage_state() is not StorageRetirementState.NOT_RETIRING or (
                    self._owner is not None
                    and not self._owner._agent_release_admissible()
                ):
                    continue
                release, entry.release = entry.release, None
                entry.taken = release
                entry.admitting = True
                try:
                    outcome = self.release_agent_resources(
                        entry.name, release or AgentRelease(), agent_id=entry.agent_id,
                    )
                except BaseException:
                    # Nothing is lost: the name stays reserved with its
                    # release registered, and the failure is logged.
                    entry.release = (
                        release if entry.release is None or release is None
                        else release.merged(entry.release)
                    )
                    raise
                finally:
                    entry.admitting = False
            finally:
                if lock is not None:
                    lock.release()
            if isinstance(outcome, AgentResourcesReleased) and outcome.admission is not None:
                failures = await self._owner._settle_agent_release(
                    entry.name, outcome.admission,
                )
                self._failures.extend(failures)
            entry.taken = None
            if entry.release is None and entry.storage_state() is (
                StorageRetirementState.NOT_RETIRING
            ):
                if self._entries.get(key) is entry:
                    self._entries.pop(key, None)
                break
        logger.info(
            "Released agent %r after its storage let go", entry.name,
        )
        if self._owner is not None:
            await self._owner._agent_released(entry.name)


def standalone_spawn_manager(agent: Any) -> Any:
    """The agent manager a standalone root's Spawn feature owns, or None.

    A standalone server has no host agent manager. Its root's descendants
    live in a manager of the root's own Spawn feature
    (``SpawnFeature.standalone_spawn_manager``), and their deferred releases,
    failed storage closes and delegated refund obligations are that
    manager's (#4328).
    """
    from kestrel_sovereign.multi_agent.agent_manager import AgentManager

    get_feature = getattr(agent, "get_feature", None)
    spawn = get_feature("SpawnFeature") if callable(get_feature) else None
    manager_of = getattr(spawn, "standalone_spawn_manager", None)
    manager = manager_of() if callable(manager_of) else None
    return manager if isinstance(manager, AgentManager) else None


def host_release_manager(state: Any) -> Any:
    """The manager whose stopped agents' releases this host reports and acts on.

    A fleet's is ``state.agent_manager``. A standalone server has none; its
    is the root's spawn manager (:func:`standalone_spawn_manager`).
    ``/health/detailed`` and the host release routes both ask this one
    function, so they never disagree about which manager they mean (#4328).
    """
    manager = getattr(state, "agent_manager", None)
    if manager is not None:
        return manager
    return standalone_spawn_manager(getattr(state, "agent", None))
