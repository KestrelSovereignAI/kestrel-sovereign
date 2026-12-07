"""One gate for every irreversible release of a stopped agent's resources.

An agent's shutdown can complete DEGRADED while the worker its storage close
started is still in the native close (#4000). Until that storage lets go,
nothing that cannot be undone may be released for that agent (#4328):

* the refund of its delegated budget, then reconciling ``_child_budgets``
  with its mandate and parent edge;
* the secure removal of its runtime namespace, by any of the three paths;
* the end of its quarantine reservation, which lets the same name be
  admitted again and its databases reopen;
* a new host lifespan.

Every one of those goes through :meth:`AgentResourceReleases.release_agent_resources`.
The owner retains a :class:`StorageRetirementHandle` for the agent when it
starts the agent's shutdown, before it admits anything, and never the agent
itself. While that handle is pending, or while a budgeted descendant's
release that credits this agent is still deferred (#2113's leaf-first
order), the function registers the release on the handle and returns a typed
:class:`AgentReleaseDeferred`, which is not a failure. When the handle
completes it runs the whole registered release exactly once, then lets the
name go. Nothing polls for that.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Optional, Protocol

from kestrel_sovereign.storage.retirement import StorageRetirementHandle

logger = logging.getLogger(__name__)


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

    @property
    def empty(self) -> bool:
        return not self.refund and self.runtime is None

    def merged(self, other: "AgentRelease") -> "AgentRelease":
        """Both releases. A runtime removal already registered stands."""
        return AgentRelease(
            refund=self.refund or other.refund,
            runtime=self.runtime if self.runtime is not None else other.runtime,
        )

    def detached(self) -> "AgentRelease":
        if self.runtime is None:
            return self
        return replace(self, runtime=self.runtime.detached())


@dataclass(frozen=True)
class AgentReleaseDeferred:
    """A release registered on the agent's retained storage handle (#4328).

    Not a failure: the release runs, whole and once, when the handle
    completes. Until then the agent's name stays reserved.
    """

    agent_name: str
    reason: str


@dataclass(frozen=True)
class AgentResourcesReleased:
    """A release admitted now; ``admission`` is the owner's admitted work."""

    agent_name: str
    admission: Any = None


class AgentReleaseOwner(Protocol):
    """What :class:`AgentResourceReleases` needs from the owner of releases."""

    def _admit_agent_release(self, name: str, release: AgentRelease) -> Any:
        """Admit ``release`` now, synchronously; return the admitted work."""

    async def _settle_agent_release(self, name: str, admission: Any) -> list[BaseException]:
        """Join admitted work; return its failures, already recorded."""

    def _agent_release_dependencies(self, name: str) -> Iterable[str]:
        """Names whose deferred releases must finish before ``name``'s."""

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

    @property
    def unsettled(self) -> bool:
        """Whether this agent still has a release, or storage, outstanding."""
        return (
            self.release is not None
            or self.running
            or (self.handle is not None and self.handle.pending)
        )


class AgentResourceReleases:
    """The retained storage handles of stopped agents, and their releases.

    Owned by the agent manager in a fleet host, and by the server in the
    standalone topology, where its only release is a new lifespan.
    """

    def __init__(self, owner: Optional[AgentReleaseOwner] = None) -> None:
        self._owner = owner
        self._entries: dict[str, _RetainedAgentStorage] = {}
        #: Failures of releases that ran after being deferred, for reporting.
        self.deferred_release_failures: list[BaseException] = []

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
        go, or a release of it is registered or running."""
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

    def deferred_agents(self) -> list[tuple[str, Optional[str]]]:
        """``(name, agent_id)`` of every agent whose release is registered."""
        return [
            (entry.name, entry.agent_id) for entry in self._entries.values()
            if entry.outstanding is not None
        ]

    def resume_deferred_releases(self) -> None:
        """Re-arm every registered release whose runner ended without it.

        A runner ends that way only when its event loop ended first.
        """
        for entry in self._entries.values():
            if entry.release is not None and not entry.running:
                self._arm(entry)

    @property
    def pending(self) -> bool:
        """Whether any agent's storage or release is still outstanding."""
        return any(entry.unsettled for entry in self._entries.values())

    def deferred_names(self) -> list[str]:
        return [name for name, _agent_id in self.deferred_agents()]

    def _deferral(self, name: str, entry: Optional[_RetainedAgentStorage]) -> Optional[str]:
        if entry is not None and entry.running and not entry.admitting:
            return "a deferred release of this agent is still running"
        if entry is not None and entry.release is not None and not entry.admitting:
            # Registered earlier and not yet run: it runs, whole, first.
            return "a deferred release of this agent has not yet run"
        if entry is not None and entry.handle is not None and entry.handle.pending:
            return "its storage is still retiring"
        if self._blocking_dependencies(entry.name if entry else name):
            return "a descendant still holds budget from it"
        return None

    def _blocking_dependencies(self, name: str) -> list[str]:
        """Descendants still holding budget that ``name``'s refund would strand."""
        if self._owner is None:
            return []
        return list(self._owner._agent_release_dependencies(name))

    def _settled(self) -> asyncio.Event:
        """Set, and replaced, each time a retained entry is let go.

        One per event loop: an ``asyncio.Event`` binds the loop that first
        waits on it, and a release re-armed on a later loop must not wait on
        an earlier loop's event.
        """
        loop = asyncio.get_running_loop()
        events = self.__dict__.setdefault("_settled_events", {})
        event = events.get(loop)
        if event is None:
            event = events[loop] = asyncio.Event()
        return event

    def notify_released(self) -> None:
        """Wake releases waiting on a descendant's hold: something let go.

        The owner calls it when a refund it admitted has finished, since
        that can end a hold no retained entry tracks.
        """
        self._notify_settled()

    def _notify_settled(self) -> None:
        events = self.__dict__.pop("_settled_events", {})
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        # Waiters on any other loop belonged to runners cancelled with it.
        event = events.get(loop)
        if event is not None:
            event.set()

    def release_agent_resources(
        self, name: str, release: AgentRelease = AgentRelease(), *,
        agent_id: Optional[str] = None,
    ) -> AgentResourcesReleased | AgentReleaseDeferred:
        """Release ``name``'s resources now, or register them on its handle.

        The only way any of them is released (see the module docstring).
        Synchronous, with no await, so the decision and the admission are
        one step: the owner calls it under its own lock, from a done
        callback, or from the task that owns the work, and joins the
        admitted work itself. An empty ``release``
        asks only to let the name go.
        """
        key = self._key(name)
        entry = self._entries.get(key)
        reason = self._deferral(name, entry)
        if reason is not None:
            if entry is None:
                entry = self._entries[key] = _RetainedAgentStorage(
                    name=name, agent_id=agent_id, handle=None,
                )
            detached = release.detached()
            entry.release = (
                detached if entry.release is None else entry.release.merged(detached)
            )
            self._arm(entry)
            logger.warning(
                "Release of agent %r deferred until its storage lets go: %s",
                name, reason,
            )
            return AgentReleaseDeferred(agent_name=name, reason=reason)
        admission = (
            self._owner._admit_agent_release(name, release)
            if self._owner is not None and not release.empty
            else None
        )
        if entry is not None and not entry.running and entry.release is None:
            # The storage has let go and nothing is left registered: the
            # name may be admitted again.
            self._entries.pop(key, None)
            self._notify_settled()
        return AgentResourcesReleased(agent_name=name, admission=admission)

    async def join_ready_releases(self) -> list[BaseException]:
        """Join every deferred release whose storage has already let go.

        A release still waiting on storage that has not let go is not
        waited for. Returns the failures of the releases joined, which their
        owner has already recorded.
        """
        observed = len(self.deferred_release_failures)
        while True:
            admissible = self._owner is None or self._owner._agent_release_admissible()
            ready = [
                entry.runner
                for entry in self._entries.values()
                if admissible
                and entry.running
                and not (entry.handle is not None and entry.handle.pending)
                and not self._blocking_dependencies(entry.name)
            ]
            if not ready:
                return list(self.deferred_release_failures[observed:])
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

    async def _wait_until_released(self, entry: _RetainedAgentStorage) -> None:
        """Wait for the handle, then for every dependency, then the owner."""
        while True:
            if entry.handle is not None and entry.handle.pending:
                await entry.handle.wait()
                continue
            blocking = [
                self._entries.get(self._key(name))
                for name in self._blocking_dependencies(entry.name)
            ]
            if not blocking:
                break
            runners = [
                dependency.runner for dependency in blocking
                if dependency is not None and dependency.running
            ]
            if runners:
                await asyncio.wait(runners)
                continue
            retiring = [
                dependency for dependency in blocking
                if dependency is not None
                and dependency.handle is not None
                and dependency.handle.pending
            ]
            if retiring:
                await retiring[0].handle.wait()
                continue
            stranded = [
                dependency for dependency in blocking
                if dependency is not None
                and dependency.release is not None
                and (dependency.runner is None or dependency.runner.cancelled())
            ]
            for dependency in stranded:
                # A registered release whose runner was cancelled, its event
                # loop having ended, before it ran. One whose runner raised
                # is not retried here: that would only repeat the failure.
                self._arm(dependency)
            if not stranded:
                # A descendant still holds budget with nothing running to
                # release it (its refund failed): this refund would strand
                # it, so it waits until something lets that go (#2113).
                await self._settled().wait()
        if self._owner is not None:
            await self._owner._agent_release_ready()

    async def _run_deferred_release(self, entry: _RetainedAgentStorage) -> None:
        """Run ``entry``'s whole registered release once its handle completes."""
        key = self._key(entry.name)
        while True:
            await self._wait_until_released(entry)
            lock = self._owner._agent_release_lock() if self._owner is not None else None
            if lock is not None:
                await lock.acquire()
            try:
                if (
                    (entry.handle is not None and entry.handle.pending)
                    or self._blocking_dependencies(entry.name)
                    or (
                        self._owner is not None
                        and not self._owner._agent_release_admissible()
                    )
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
                self.deferred_release_failures.extend(failures)
            entry.taken = None
            if entry.release is None and not (
                # A handle retained while this release ran keeps the name.
                entry.handle is not None and entry.handle.pending
            ):
                if self._entries.get(key) is entry:
                    self._entries.pop(key, None)
                self._notify_settled()
                break
        logger.info(
            "Released agent %r after its storage let go", entry.name,
        )
        if self._owner is not None:
            await self._owner._agent_released(entry.name)
