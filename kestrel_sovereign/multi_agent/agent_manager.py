"""
In-process multi-agent manager for Kestrel.

Manages multiple KestrelAgent instances within a single process.
Used for Cloud Run deployments where running separate processes per agent
is impractical, and for any deployment that wants multi-agent in one server.

Replaces ProcessManager for in-process use; ProcessManager is still
available for local dev (separate OS processes per agent).
"""

import asyncio
import copy
import functools
import inspect
import logging
import math
import os
import stat
import sys
import tempfile
import time
from collections import deque
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable, List, Mapping, Optional

from kestrel_sovereign._async_ownership import (
    OwnedTaskAdmission,
    await_owned_task,
    create_owned_task,
    owned_task_error,
    wait_owned_tasks_until,
)
from kestrel_sovereign._async_rwlock import AsyncReaderWriterLock
from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    _explicit_control_chain,
    execution_finite_error,
    execution_observation_error,
    is_execution_control_error,
)
from kestrel_sovereign.identity.local_anchor import (
    AgentDIDLookupMode,
    read_anchor_agent_did,
    read_anchor_agent_did_sync,
)
from kestrel_sovereign.identity.runtime_identity import IdentityReadinessError
from kestrel_sovereign.kestrel_agent import (
    KestrelAgent,
    arm_host_authority_deadline,
    await_agent_shutdown_completion,
    await_lifecycle_task_completion,
    disarm_host_authority_deadline,
    expire_host_authority_deadline,
)
from kestrel_sovereign.kestrel_config.constants import SHUTDOWN_TIMEOUT
from kestrel_sovereign.llm.lifecycle import (
    UnpublishedLLMOwner,
    drain_unpublished_llm_owners,
    retire_unpublished_llm,
)
from kestrel_sovereign.llm.service import LLMService
from kestrel_sovereign.mcp_oauth import MCPOAuthHostPolicy
from kestrel_sovereign.spawn.authority_registry import (
    PendingSpawnAuthority,
    SpawnAuthorityRegistry,
    SpawnAuthorityWitness,
    _identity_anchor_birth_status,
)
from kestrel_sovereign.spawn.delegated_obligations import (
    DEFER_AWAITING_CHILD_SETTLEMENT,
    SKIPPED_AMOUNT_NOT_FIXED,
    SKIPPED_CHANGED_DURING_PASS,
    SKIPPED_CREDITOR_NOT_LIVE,
    SKIPPED_MIN_INTERVAL,
    SKIPPED_OPERATOR_CONFLICT_HOLD,
    SKIPPED_RELEASE_IN_PROGRESS,
    STATE_OPEN,
    TRIGGER_DEBTOR_RELEASE,
    TRIGGER_OPERATOR,
    DelegatedObligationStore,
    DelegatedObligationStoreError,
    DelegatedRefundHeld,
    DelegatedRefundObligation,
    DelegatedSettlementPass,
    ObligationPassResult,
    deferred_after_pass,
    has_open_descendant_obligation,
    leaf_first,
    pass_is_due,
    utc_now,
    with_descendant_obligations,
)
from kestrel_sovereign.spawn.delegated_wallet import (
    DelegatedSettlementOutcome,
    _currency_value,
    _default_currency_for,
    create_delegated_wallet,
    refuse_unsettled_delegated_spawn,
    require_delegated_settlement_capability,
    settle_delegated_allocation,
)
from kestrel_sovereign.spawn.mandate import (
    PersistedSpawnMandateExpiredError,
    SpawnMandate,
    remaining_spawn_ttl_seconds,
    sign_mandate,
    validate_spawn_max_child_depth,
    verify_mandate,
)
from kestrel_sovereign.stop.types import AuthoritativeStopDescendant

from kestrel_sovereign.storage.retirement import (
    agent_raw_storage,
    agent_storage_retirement_handle,
)

from .agent_release import (
    AgentRelease,
    AgentReleaseDeferred,
    AgentResourceReleases,
    AgentResourcesReleased,
    DeferredReleaseFailure,
    RuntimeNamespaceRelease,
)
from .config import (
    RETIRED_SPAWN_MARKER,
    LocalAgentConfig,
    MultiAgentConfig,
    spawn_retirement_denies_startup,
)

logger = logging.getLogger(__name__)

_BATCH_STAGE_CALLBACK: ContextVar[
    Optional[Callable[[str, KestrelAgent], Awaitable[None]]]
] = ContextVar("kestrel_batch_stage_callback", default=None)
_BATCH_ACTIVE_BOOT_SEMAPHORE: ContextVar[Optional[asyncio.Semaphore]] = ContextVar(
    "kestrel_batch_active_boot_semaphore",
    default=None,
)
_STANDALONE_AUTHORITY_ROOTS: ContextVar[tuple[KestrelAgent, ...]] = ContextVar(
    "kestrel_standalone_authority_roots",
    default=(),
)

_QUARANTINED_SHUTDOWN_HISTORY_LIMIT = 128
_UNSAFE_QUARANTINED_FAILURE_LIMIT = 128
_UNSAFE_REMOVAL_BUDGET_RELEASE_FAILURE_LIMIT = 128
_QUARANTINED_METADATA_TEXT_LIMIT = 256
#: Why the terminal drain cancels a quarantined shutdown's remote work; the
#: sync service logs each cancelled upload as "snapshot to <target>
#: cancelled at shutdown budget" (#4028).
SHUTDOWN_BUDGET_CANCELLATION_REASON = "shutdown budget"


def cancel_remote_work_at_shutdown_budget(
    cancel_remote_work: Optional[Callable[[str], List[str]]], owner: str,
) -> List[str]:
    """Call one agent's remote-work canceller; describe what it cancelled.

    A canceller that fails is logged and reported as cancelling nothing:
    the caller must still join every stopping agent's local cleanup, which
    an escaping error would skip. Process-control evidence propagates.
    """
    if cancel_remote_work is None:
        return []
    try:
        return list(cancel_remote_work(SHUTDOWN_BUDGET_CANCELLATION_REASON))
    except Exception as failure:
        if is_execution_control_error(failure):
            raise
        logger.warning(
            "Could not cancel the retained remote work of %s at the shutdown "
            "budget: %s",
            owner,
            failure,
            exc_info=True,
        )
        return []
_RUNTIME_OFFBOARD_TIMEOUT_ENV = "KESTREL_RUNTIME_OFFBOARD_TIMEOUT_S"
_DEFAULT_RUNTIME_OFFBOARD_TIMEOUT_S = 30.0
StartupAuthorityChain = tuple[tuple[str, str], ...]


class _ManagerCleanupControl(ExecutionAuthorityError):
    """One strongest original plus necessary ownership, never source history."""


def _merge_manager_cleanup_control(previous, error):
    """Reduce only this manager's terminal latch; never rewrite its sources.

    Display acknowledgement cannot settle native custody. Keep exact generic
    retirement debts conservatively: an arbitrary successful Task is not proof
    of its resource's retirement. Typed ACK receipts have their own precise
    reset contract, so only those confirmed retired receipts can be compacted.
    """
    from kestrel_sovereign.execution_custody import (
        AcknowledgedExecutionCommit,
        _native_source_originals,
        execution_cleanup_debts,
        execution_commit_outcome,
        execution_denial_scopes,
    )
    root = previous.__cause__ if isinstance(previous, _ManagerCleanupControl) else None
    compacted = bool(getattr(previous, "_manager_sources_compacted", False))
    unscoped = bool(getattr(previous, "_kestrel_unscoped_execution_denial", False))
    priority = {None: 0, "committed": 1, "unknown": 2}
    for value in (previous, error):
        for source in _native_source_originals(value):
            if isinstance(source, _ManagerCleanupControl):
                # A completed owner may forward another manager's already
                # compacted summary. Unwrapping its selected root must not
                # relocalize discarded scope evidence to that one tenant.
                compacted |= bool(getattr(source, "_manager_sources_compacted", False))
                unscoped |= bool(getattr(source, "_kestrel_unscoped_execution_denial", False))
                source = source.__cause__
            if source is None:
                continue
            if root is not None and source is not root:
                compacted = True
            if root is None or priority[execution_commit_outcome(source)] > priority[execution_commit_outcome(root)]:
                root = source
    summary = _ManagerCleanupControl("manager cleanup retains original native control")
    summary.__cause__ = root
    summary._manager_sources_compacted = compacted
    outcomes = (execution_commit_outcome(previous), execution_commit_outcome(error))
    if "unknown" in outcomes:
        summary._kestrel_unresolved_commit_outcome = "unknown"
    elif "committed" in outcomes:
        summary._kestrel_unresolved_commit_outcome = "committed"
    scopes = execution_denial_scopes(root)
    if scopes:
        summary._kestrel_denied_execution_scopes = scopes
    if compacted or unscoped or not scopes:
        # Compaction is not evidence that other sources belonged to the
        # selected root's tenant. This aggregate reader grants no work.
        summary._kestrel_unscoped_execution_denial = True
    debts, receipts = [], []
    for value in (previous, error):
        for resource, owner in execution_cleanup_debts(value):
            if not any(resource is old and owner is old_owner for old, old_owner in debts):
                debts.append((resource, owner))
        for carrier in _explicit_control_chain(value):
            for receipt in vars(carrier).get("_kestrel_acknowledged_commits", ()):
                if not isinstance(receipt, AcknowledgedExecutionCommit):
                    continue
                try:
                    retired = receipt.retired
                except BaseException:
                    retired = False  # Failed observation is never a reset ACK.
                if not retired and all(receipt is not old for old in receipts):
                    # Preserve the mutable retirement record itself, including
                    # an original reset owner that has not yet been published.
                    receipts.append(receipt)
    if debts:
        summary._kestrel_native_retirement_debts = tuple(debts)
    if receipts:
        summary._kestrel_acknowledged_commits = tuple(receipts)
    return summary


@dataclass(frozen=True, slots=True)
class HostedIsolatedRuntimeLifecyclePolicy:
    """Host-supplied lifecycle policy bound to one loaded agent."""

    idle_timeout_seconds: float | None = None
    idle_timeouts: Mapping[str, float | None] = field(default_factory=dict)
    telemetry_observer: Callable[[object], object] | None = None


def _parse_runtime_offboard_timeout(value: object) -> float:
    """Parse the operator cleanup bound with one actionable error contract."""

    try:
        timeout = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{_RUNTIME_OFFBOARD_TIMEOUT_ENV} must be finite and positive"
        ) from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(
            f"{_RUNTIME_OFFBOARD_TIMEOUT_ENV} must be finite and positive"
        )
    return timeout


RUNTIME_OFFBOARD_TIMEOUT_S = _parse_runtime_offboard_timeout(
    os.environ.get(
        _RUNTIME_OFFBOARD_TIMEOUT_ENV,
        str(_DEFAULT_RUNTIME_OFFBOARD_TIMEOUT_S),
    )
)


def public_exception_type_name(error: BaseException) -> str:
    """Return the first non-private exception class for API-safe metadata."""

    for candidate in type(error).__mro__:
        if issubclass(candidate, BaseException) and not candidate.__name__.startswith(
            "_"
        ):
            return candidate.__name__
    return "RuntimeError"


class RuntimeOffboardingRetainedError(RuntimeError):
    """A stopped agent was unpublished without observed runtime-tree removal.

    Runtime removal is deliberately not transactional with process shutdown:
    once shutdown succeeds, restoring routing or scheduler authority would
    expose a dead agent. This error gives administrative callers an explicit,
    machine-readable custody outcome without including filesystem error text
    that may contain host details. ``cleanup_pending`` distinguishes a bounded
    wait whose manager-owned worker may still succeed from a completed cleanup
    failure that definitively retained the tree.
    """

    def __init__(
        self,
        *,
        agent_name: str,
        agent_id: str,
        runtime_path: Optional[Path],
        cause: BaseException,
        cleanup_pending: bool = False,
    ) -> None:
        self.agent_name = agent_name
        self.agent_id = agent_id
        self.runtime_path = runtime_path
        self.cause = cause
        self.cleanup_pending = cleanup_pending
        if is_execution_control_error(cause):
            self.__cause__ = cause
        self.metadata = {
            "code": "runtime_offboarding_retained",
            "agent": agent_name,
            "agent_id": agent_id,
            "agent_removed": True,
            "runtime_retained": True,
            "runtime_cleanup_pending": cleanup_pending,
            "runtime_cleanup_state": "pending" if cleanup_pending else "retained",
            "cause_type": public_exception_type_name(cause),
        }
        if cleanup_pending:
            message = (
                f"Agent {agent_name!r} was shut down and unpublished; secure "
                "runtime offboarding is still pending in manager-owned cleanup."
            )
        else:
            message = (
                f"Agent {agent_name!r} was shut down and unpublished, but secure "
                "runtime offboarding failed; the tenant tree was retained."
            )
        super().__init__(message)


class RuntimeOffboardingNotPerformedError(RuntimeError):
    """A destructive request stopped the agent but deleted no runtime tree.

    This is intentionally distinct from a failed deletion: an already-absent
    namespace normally has no tree to retain, while a storage-backed agent has
    no hosted namespace that Core is authorized to delete. A lifecycle race
    may know only that routing is already absent; ``custody_unknown`` keeps that
    narrower evidence from becoming a false deletion claim. Administrative
    callers must never translate these outcomes into ``runtime_offboarded=true``.
    """

    def __init__(
        self,
        *,
        agent_name: str,
        agent_id: str,
        cleanup_state: str,
    ) -> None:
        if cleanup_state not in {
            "already_absent",
            "not_hosted",
            "custody_unknown",
        }:
            raise ValueError("invalid runtime offboarding no-op state")
        self.agent_name = agent_name
        self.agent_id = agent_id
        self.cleanup_state = cleanup_state
        self.custody_unknown = cleanup_state == "custody_unknown"
        self.metadata = {
            "code": "runtime_offboarding_not_performed",
            "agent": agent_name,
            "agent_id": agent_id,
            "agent_removed": True,
            "runtime_offboard_requested": True,
            "runtime_offboarded": False,
            "runtime_cleanup_pending": False,
            "runtime_cleanup_state": cleanup_state,
            "runtime_already_absent": cleanup_state == "already_absent",
        }
        if self.custody_unknown:
            self.metadata.update(
                {
                    "runtime_already_absent": False,
                    "runtime_custody_known": False,
                    "runtime_retention_unknown": True,
                }
            )
            message = (
                f"Agent {agent_name!r} was already shut down and unpublished; "
                "this request performed no secure runtime offboarding, so "
                "runtime custody requires operator reconciliation."
            )
        elif cleanup_state == "already_absent":
            self.metadata.update(
                {
                    "runtime_retained": False,
                    "hosted_runtime_configured": True,
                }
            )
            message = (
                f"Agent {agent_name!r} was shut down and unpublished; its hosted "
                "runtime namespace was already absent, so no tree was deleted."
            )
        else:
            self.metadata.update(
                {
                    "runtime_retained": True,
                    "hosted_runtime_configured": False,
                }
            )
            message = (
                f"Agent {agent_name!r} was shut down and unpublished; it has no "
                "hosted runtime namespace for secure offboarding."
            )
        super().__init__(message)


class ChildTerminationReconciliationError(RuntimeError):
    """A removed child needs operator reconciliation of manager bookkeeping.

    This typed lifecycle outcome lets tool callers distinguish an operational
    post-removal reconciliation failure from an arbitrary exception.  The
    original exception remains available to server-side operators only; its
    text is never part of the public metadata contract.
    """

    def __init__(self, *, child_name: str, cause: Exception) -> None:
        self.child_name = child_name
        self.cause = cause
        self.__cause__ = cause
        self.metadata = {
            "code": "child_termination_reconciliation_failed",
            "child_name": child_name,
            "cause_type": public_exception_type_name(cause),
        }
        super().__init__(
            f"Child {child_name!r} was removed, but lifecycle bookkeeping "
            "requires operator reconciliation."
        )


class ChildTerminationNotPerformedError(RuntimeError):
    """The named child was not removed after descendant teardown was attempted.

    Descendant terminal outcomes still need to reach the tool caller, but none
    of them proves that the requested child was stopped.  This leaf makes that
    negative result explicit so a grouped descendant failure cannot be
    misreported as successful termination of the named child.
    """

    def __init__(self, *, child_name: str) -> None:
        self.child_name = child_name
        self.metadata = {
            "code": "child_termination_not_performed",
            "child_name": child_name,
            "agent_removed": False,
        }
        super().__init__(f"Child {child_name!r} was not removed.")


class PersistedSpawnParentUnavailableError(RuntimeError):
    """A signed child receipt cannot be verified without its live parent."""


def _agent_runtime_path(agent: object) -> Optional[Path]:
    scope = getattr(agent, "isolated_runtime_scope", None)
    path = getattr(scope, "path", None)
    return path if isinstance(path, Path) else None


def _contains_lifecycle_cancellation(error: BaseException | None) -> bool:
    if isinstance(error, asyncio.CancelledError):
        return True
    if isinstance(error, BaseExceptionGroup):
        return any(_contains_lifecycle_cancellation(item) for item in error.exceptions)
    return False


def _uncommitted_spawn_not_hosted_cancellation(
    error: BaseException,
) -> Optional[bool]:
    """Classify the one cleanup no-op an uncommitted spawn may reconcile.

    A storage-backed child has no hosted namespace to offboard. Once its
    process is shut down, rollback can still be complete, but only after the
    caller verifies that routing and the delegated hold are gone. Accept one
    Core-typed ``not_hosted`` outcome, optionally grouped solely with lifecycle
    cancellation. Every other custody state or operational/programmer failure
    remains visible to the spawn owner.
    """

    leaves: list[BaseException] = []

    def collect(candidate: BaseException) -> None:
        if isinstance(candidate, BaseExceptionGroup):
            for nested in candidate.exceptions:
                collect(nested)
            return
        leaves.append(candidate)

    collect(error)
    no_hosted = [
        candidate
        for candidate in leaves
        if isinstance(candidate, RuntimeOffboardingNotPerformedError)
        and candidate.cleanup_state == "not_hosted"
    ]
    if len(no_hosted) != 1 or any(
        not isinstance(
            candidate,
            (RuntimeOffboardingNotPerformedError, asyncio.CancelledError),
        )
        for candidate in leaves
    ):
        return None
    if any(
        isinstance(candidate, RuntimeOffboardingNotPerformedError)
        and candidate.cleanup_state != "not_hosted"
        for candidate in leaves
    ):
        return None
    return any(isinstance(candidate, asyncio.CancelledError) for candidate in leaves)


def _is_lifecycle_terminal_outcome(error: BaseException) -> bool:
    """Whether a lifecycle owner may aggregate this outcome and keep sweeping."""

    if is_execution_control_error(error):
        return True
    if isinstance(error, (Exception, asyncio.CancelledError)):
        return True
    if isinstance(error, BaseExceptionGroup):
        return all(_is_lifecycle_terminal_outcome(item) for item in error.exceptions)
    return False


def _raise_lifecycle_outcomes(message: str, outcomes: list[BaseException]) -> None:
    terminal = execution_observation_error(*outcomes, message=message)
    if terminal is not None:
        raise terminal


def _lifecycle_boundary_error(message: str, failure: BaseException) -> BaseException:
    """Add ordinary diagnostics without demoting original terminal control."""

    if is_execution_control_error(failure) or not _is_lifecycle_terminal_outcome(failure):
        return failure
    diagnostic = RuntimeError(message)
    diagnostic.__cause__ = failure
    return diagnostic


async def _collect_lifecycle_task_completion(
    task: "asyncio.Future[object]", *, withdrawals: list[BaseException],
) -> tuple[bool, BaseException | None]:
    """Collect raised join outcomes before independent owned cleanup proceeds.

    The lifecycle helper intentionally raises unexpected source groups. That
    is a terminal result, not permission for an enclosing owner to abandon
    other original Tasks. If observation itself failed before settlement,
    join the SAME Task through the canonical completion-only owner first.
    """
    try:
        return await await_lifecycle_task_completion(task, withdrawals=withdrawals)
    except BaseException as error:
        later = None
        if not task.done():
            outcome = await await_owned_task(task)
            later = outcome.error
            if outcome.cancellation is not None and all(
                prior is not outcome.cancellation for prior in withdrawals
            ):
                withdrawals.append(outcome.cancellation)
        return bool(withdrawals), execution_observation_error(error, later, *withdrawals)


@dataclass(frozen=True)
class InflightRuntimeOffboarding:
    """Manager-owned filesystem deletion started after terminal shutdown."""

    agent_name: str
    agent_id: str
    runtime_path: Optional[Path]
    task: "asyncio.Task[object]"
    publication_error: Optional[BaseException] = None


@dataclass
class RuntimeOffboardingAdmission:
    """Caller-visible witness that destructive filesystem work was started.

    Administrative callers may mutate durable desired state before invoking
    :meth:`AgentManager.remove_agent`.  A cold agent has no routing entry from
    which those callers could infer whether runtime cleanup was admitted, so
    the manager marks this witness at the actual task-admission boundary.
    """

    started: bool = False


@dataclass(frozen=True)
class SpawnRetirementAdmission:
    """Exact crash-ordering intent owned by one destructive removal."""

    witness: SpawnAuthorityWitness
    transitioned: bool


def _runtime_offboarding_outcome_error(
    *,
    agent_name: str,
    agent_id: str,
    result: object,
) -> Optional[BaseException]:
    """Translate one typed filesystem custody result without path inference."""

    from kestrel_sovereign.features.isolated_runtime import (
        RuntimeNamespaceCleanupOutcome,
    )

    if result is RuntimeNamespaceCleanupOutcome.REMOVED:
        return None
    if isinstance(result, AgentReleaseDeferred):
        # Registered on the agent's storage handle; not a failure (#4328).
        return None
    if (
        result is RuntimeNamespaceCleanupOutcome.ALREADY_ABSENT
        or result is RuntimeNamespaceCleanupOutcome.NOT_HOSTED
    ):
        return RuntimeOffboardingNotPerformedError(
            agent_name=agent_name,
            agent_id=agent_id,
            cleanup_state=result.value,
        )
    return TypeError("secure runtime offboarding returned an invalid outcome")


def _bounded_shutdown_metadata(value: object) -> str:
    """Keep operator-visible quarantine metadata safe and bounded."""

    text = str(value).replace("\x00", " ").replace("\r", " ").replace("\n", " ")
    if len(text) > _QUARANTINED_METADATA_TEXT_LIMIT:
        return text[: _QUARANTINED_METADATA_TEXT_LIMIT - 1] + "…"
    return text


@dataclass(frozen=True)
class A2AHostedPolicy:
    """Manager-owned immutable inbound policy for one published recipient."""

    generation: int
    recipient: object
    recipient_id: str
    resolver: object
    authorizer: object
    router: object
    requester: object


class SpawnAuthorityGraphError(RuntimeError):
    """Durable signed spawn receipts do not form one safe authority forest."""


@dataclass
class QuarantinedShutdownReaper:
    """Observable ownership record for cleanup that outlived agent removal.

    The control plane has already withdrawn this generation from routing and
    fenced any delegated budget.  The reaper retains an exact shutdown or
    refund task, so durable storage and a blocked spend/refund cannot be
    reclaimed or garbage-collected underneath cancellation-resistant work.
    """

    reaper_id: str
    agent_name: str
    canonical_agent_name: str
    agent_id: str
    task: "asyncio.Future[object]"
    started_monotonic: float
    runtime_outcome_required: bool = False
    completed_monotonic: Optional[float] = None
    failure: Optional[str] = None
    publication_error: Optional[BaseException] = None
    #: Cancels the remote work (an upload in flight) this cleanup waits on,
    #: returning a description of each piece cancelled. The terminal drain
    #: calls it once the host shutdown budget is spent (#4028).
    cancel_remote_work: Optional[Callable[[str], List[str]]] = None
    remote_work_cancelled: bool = False
    #: The routing name whose retained release this cleanup's end may let go.
    release_name: Optional[str] = None


@dataclass(frozen=True)
class QuarantinedShutdownHistory:
    """Bounded, metadata-only outcome retained after a cleanup task settles."""

    reaper_id: str
    agent_name: str
    canonical_agent_name: str
    agent_id: str
    started_monotonic: float
    completed_monotonic: float
    failure: Optional[str]


@dataclass
class InflightRemovalBudgetRelease:
    """One ordinary delegated-budget release admitted before a terminal drain."""

    release_id: str
    child_name: str
    task: "asyncio.Future[object]"
    started_monotonic: float


@dataclass(frozen=True)
class _AdmittedAgentRelease:
    """The work ``release_agent_resources`` admitted for one agent (#4328)."""

    budget_release: Optional[InflightRemovalBudgetRelease] = None
    runtime_removal: object = None
    runtime_agent_id: Optional[str] = None


@dataclass(frozen=True)
class UnsafeRemovalBudgetReleaseFailure:
    """Bounded, acknowledgeable evidence that an ordinary refund failed."""

    release_id: str
    child_name: str
    started_monotonic: float
    completed_monotonic: float
    failure: str


@dataclass
class AgentOperationAdmission:
    """One named create/load/spawn operation that owns publication or rollback.

    A routing name is a single-writer resource.  The operation that reserves it
    owns every initialized result until it either publishes that exact result or
    shuts it down.  Spawn operations extend the same ownership through their
    budget and mandate commit, which gives a terminal fleet shutdown one
    joinable boundary instead of a best-effort ``_pending_spawns`` count.
    """

    name: str
    canonical_name: str
    kind: str
    registration_epoch: int
    owner_task: "asyncio.Task[object] | None"
    # Identity resolution precedes agent construction. A concurrently loading
    # signed child must be able to discover that an already-admitted operation
    # is resolving its parent even before that parent enters
    # ``_initializing_agents``.
    resolved_agent_id: str | None = None
    agent_id_resolution_event: asyncio.Event | None = None
    candidate_staged_event: asyncio.Event | None = None
    spawn_task: "asyncio.Future[object] | None" = None
    child: Optional[KestrelAgent] = None
    spawn_parent: Optional[KestrelAgent] = None
    # Publication and spawn-governance commits are deliberately separate. A
    # spawned child receives its delegated custody before create/load makes it
    # routable, but its spawning operation still owns it until the parent
    # relationship and cap-slot bookkeeping commit below.
    published: bool = False
    committed: bool = False
    # The final signed mandate is projected into the restrictive runtime maps
    # before a live child becomes routable.  It is still provisional until the
    # later budget + governance commit converts the spawn slot, but every
    # route and ready hook must already observe the child's depth/feature
    # ceiling during that interval.
    provisional_spawn_authority: bool = False
    # True only while this spawn owns one slot in ``_pending_spawns``.  The
    # final governance commit converts that reservation into a child mandate
    # under the same lock, so concurrent restored children cannot overflow the
    # cap and concurrent successful spawns do not double-count one another.
    spawn_slot_active: bool = False
    # A cold restore can make one already-published pending spawn the loser at
    # governance commit. Other pending spawns wait for this exact slot to reach
    # terminal rollback instead of also rejecting against the same transient
    # over-cap snapshot.
    spawn_cap_rejected: bool = False
    spawn_slot_terminal: "asyncio.Future[None] | None" = None
    # A ``remove_agent(False)`` rollback inspection found this operation's
    # child or hold still live.  The public spawn tail must not let a later
    # cancellation overwrite the rollback failure with a bare cancellation.
    rollback_incomplete: bool = False
    # The signed edge is written before the final governance commit. Retain its
    # exact storage witness from before the await so rollback can revoke even an
    # add whose commit succeeded immediately before caller cancellation.
    spawn_receipt_graph: object | None = None
    spawn_receipt_source_id: str | None = None
    spawn_receipt_target_id: str | None = None
    spawn_receipt_unsigned_properties: dict[str, object] | None = None
    # A config-driven host must select this child on its next boot. The exact
    # registration is retained until the spawn commits so rollback can remove
    # only the row this operation wrote, without erasing later operator edits.
    spawn_startup_config: LocalAgentConfig | None = None
    spawn_startup_config_path: Path | None = None
    # The local config is known after inception and before nested load. Keep it
    # on the owning admission so both the host authority registry and restart
    # roster can become durable before the child is published.
    spawn_candidate_config: LocalAgentConfig | None = None
    spawn_authority_witness_did: str | None = None
    spawn_authority_witness_mandate: SpawnMandate | None = None
    # Before inception can create a discoverable database, a durable registry
    # reservation denies restart for this name/data slot. The final signed
    # witness atomically replaces it once the child's DID exists.
    spawn_authority_pending_id: str | None = None
    # Exact parent authority captured at spawn admission. The child commit must
    # revalidate these witnesses after inception/provider I/O has yielded.
    spawn_parent_name: str | None = None
    spawn_parent_agent: Optional[KestrelAgent] = None
    spawn_parent_mandate: Optional[SpawnMandate] = None
    # A live spawn installs this private initializer handoff before entering
    # create -> load. The load path must await it after initialization and
    # before routing publication, so the final-child-DID signed receipt is
    # durable before any peer can address the child.
    before_publish: Optional[Callable[[KestrelAgent], Awaitable[None]]] = None
    # If publication does not commit after ``before_publish`` starts, this
    # inverse must run while the unpublished child's storage is still live.
    # A failed inverse leaves cleanup with the outer spawn owner; closing the
    # graph first would make a possibly-committed signed receipt irrevocable.
    before_publish_rollback: Optional[
        Callable[[KestrelAgent], Awaitable[None]]
    ] = None
    unpublished_cleanup_deferred_to_spawn: bool = False
    # The signed host-authority watchdog cancelled this exact operation. Batch
    # startup converts that owned cancellation into an ordinary per-agent expiry
    # failure after cleanup, instead of treating it as operator cancellation of
    # the entire fleet load.
    host_authority_expired: bool = False


@dataclass(frozen=True, slots=True)
class TerminalDescendantSpawnFence:
    """One owner's lease excluding new child spawns from a parent DID."""

    parent_did: str
    nonce: int


@dataclass(slots=True)
class _OwnedLifecycleOperation:
    """One retained lifecycle operation and its original physical attempt.

    This record replaces the callback in the existing agent custody slot.
    Failed admission/retirement stays here, never a second native attempt or
    a successful publication ACK. Observer withdrawal is finite caller state,
    not shared registration history.
    """

    operation: Callable[[], Awaitable[None]]
    phase: str = "host_onboarding_rollback"
    resource: object | None = None
    admission: OwnedTaskAdmission = field(default_factory=OwnedTaskAdmission)
    attempted: bool = False
    opening: BaseException | None = None
    failure: BaseException | None = None
    harvested: bool = False

    def start(self, name: str) -> None:
        """Inventory acceptance synchronously, including publication refusal."""
        if not self.attempted:
            self.attempted = True
            try:
                create_owned_task(
                    self.operation(), name=f"{self.phase}:{name}",
                    retain_originals=True, admission=self.admission,
                )
            except BaseException as error:
                self.opening = error

    async def join(
        self, name: str, *, withdrawals: list[BaseException] | None = None,
        finite_errors: list[BaseException] | None = None,
    ) -> tuple[bool, BaseException | None]:
        self.start(name)
        task = self.admission.task
        outcome = await await_owned_task(task) if task is not None else None
        if not self.harvested:
            physical = execution_finite_error(
                self.opening, owned_task_error(task) if task is not None else None,
                retain_originals=True, isolate_control_originals=True,
            )
            if physical is not None:
                debt = RuntimeError("original lifecycle operation did not retire")
                from kestrel_sovereign.execution_custody import (
                    execution_native_source_error,
                )
                debt.__cause__ = execution_native_source_error(physical) or physical
                debt._kestrel_native_retirement_debts = ((self.resource if self.resource is not None else self, task),)
                self.failure = execution_finite_error(
                    physical, debt, retain_originals=True,
                    isolate_control_originals=True,
                )
            self.harvested = True
        if outcome is not None and is_execution_control_error(outcome.error):
            self.failure = execution_finite_error(
                self.failure, outcome.error, retain_originals=True,
                isolate_control_originals=True,
            )
        withdrawal = outcome.cancellation if outcome is not None else None
        if withdrawal is not None and withdrawals is not None:
            withdrawals.append(withdrawal)
        # A pending cancellation count may already have been handled by the
        # body. Only an actual newly delivered withdrawal is a join outcome.
        cancelled = withdrawal is not None
        if finite_errors is not None:
            finite_errors.extend(error for error in (self.failure, outcome.error if outcome is not None else None, withdrawal)
                                 if error is not None)
            return cancelled, None
        return cancelled, execution_finite_error(
            self.failure, outcome.error if outcome is not None else None, withdrawal, retain_originals=True,
            isolate_control_originals=True,
        )


class _DynamicSchedulerTenantRegistration:
    """Own one runtime tenant's scheduler authority until host onboarding."""

    def __init__(
        self,
        manager: "AgentManager",
        name: str,
        agent_id: str,
        config: LocalAgentConfig,
        lifecycle_lock: AsyncReaderWriterLock,
        rollback_protocol: Optional[Callable[[], Awaitable[None]]],
    ) -> None:
        self._manager = manager
        self._name = name
        self._agent_id = agent_id
        self._config = config
        self._lifecycle_lock = lifecycle_lock
        self._rollback_protocol = rollback_protocol
        self.registration_nonce = getattr(
            rollback_protocol, "scheduler_registration_nonce", None
        )
        self._finished = False
        self._rollback_owner = _OwnedLifecycleOperation(
            self.rollback, phase="scheduler_tenant_rollback", resource=self,
        )

    def commit(self) -> None:
        """Publish the registration by opening scheduler execution scope."""

        if self._finished:
            return
        self._finished = True
        # Preparing the durable registration deliberately does not make the
        # DID executable: post-load and host onboarding can still fail after
        # that point, and a claim would adopt its private registration rows.
        # This synchronous publication precedes releasing the lifecycle writer
        # so a host scheduler can observe the DID only after onboarding has
        # committed and no rollback can still own its durable state.
        self._manager._scheduler_execution_scope.add(self._agent_id)
        self._lifecycle_lock.release()

    async def rollback(self) -> None:
        """Revoke scope first, then remove registration-owned durable state."""

        if self._finished:
            return
        self._finished = True
        manager = self._manager
        manager._scheduler_execution_scope.discard(self._agent_id)
        failure: Optional[BaseException] = None
        try:
            if self._rollback_protocol is not None:
                await self._rollback_protocol()
        except BaseException as error:
            failure = error
        finally:
            entry = manager._scheduler_authority_by_did.get(self._agent_id)
            if entry == (self._name, self._config):
                manager._scheduler_authority_by_did.pop(self._agent_id, None)
                if (
                    manager._scheduler_authority_by_name.get(self._name)
                    == self._agent_id
                ):
                    manager._scheduler_authority_by_name.pop(self._name, None)
            self._lifecycle_lock.release()
        if failure is not None:
            raise failure


def _has_shutdown_completion_contract(agent: object) -> bool:
    """Whether this object exposes Kestrel's joinable shutdown continuation.

    The manager's construction seam is intentionally patchable in unit tests,
    where ``KestrelAgent`` itself may be replaced with a ``MagicMock``.  Check
    the async contract rather than using ``isinstance`` against a patched
    module global.
    """
    return inspect.iscoroutinefunction(
        getattr(agent, "wait_for_shutdown_completion", None)
    )


def _has_shutdown_reaper_handoff_contract(agent: object) -> bool:
    """Whether an agent can safely retain its own timed-out shutdown task.

    Only the concrete agent lifecycle supplies this contract.  Looking on the
    class avoids accidentally treating a ``MagicMock``-fabricated attribute as
    proof that an arbitrary test/legacy object can keep its durable storage
    alive after the manager withdraws it from routing.
    """

    return callable(getattr(type(agent), "handoff_shutdown_to_reaper", None))


def _loaded_agent_did(agent: object) -> Optional[str]:
    """Return a concrete agent DID without trusting a dynamic test proxy.

    Still ``did`` then ``agent_id`` rather than the shared
    ``resolve_scoped_agent_did`` guard (#3246): this is the manager's
    routing and lineage identity, the read end of the host-attested local
    task route, and its suite builds agents carrying ``agent_id`` alone.
    On a real agent the two attributes are one value. Routing it is a
    suite-wide double change tracked in #3251; the census test in
    ``tests/unit/test_scoped_agent_did_guard.py`` registers this copy.
    """

    for attribute in ("did", "agent_id"):
        value = getattr(agent, attribute, None)
        if isinstance(value, str) and value:
            return value
    return None


def _loaded_agent_bound_dids(agent: object) -> frozenset[str]:
    """Return the stable DID and verified runtime-identity aliases.

    A rotated agent keeps its legacy DID as the manager routing identity while
    signing new artifacts as its successor DID.  Only expand aliases when the
    loaded identity itself contains the stable DID; an unrelated mutable
    identity object must not manufacture a parent binding.
    """

    stable_did = _loaded_agent_did(agent)
    if stable_did is None:
        return frozenset()
    return _identity_bound_dids(stable_did, vars(agent).get("identity"))


def _identity_bound_dids(stable_did: str, identity: object) -> frozenset[str]:
    """Return verified aliases only when an identity includes its stable anchor."""

    identity_dids = {
        candidate
        for candidate in (
            getattr(identity, "legacy_did", None),
            getattr(identity, "new_did", None),
        )
        if isinstance(candidate, str) and candidate
    }
    if stable_did not in identity_dids:
        return frozenset({stable_did})
    return frozenset({stable_did, *identity_dids})


# --- The startup roster ------------------------------------------------------
#
# Which agents a host starts is decided here, once, for both the host's own
# startup (``AgentManager``) and ``kestrel doctor`` (#3878): the registry is
# reconciled against durable spawn authority, then every ``autostart`` row and
# each cold ancestor an active signed child needs is selected, less a durably
# retired child. Nothing below writes.


class StartupRosterError(RuntimeError):
    """Host startup refuses this roster against its durable spawn authority."""


class StartupRosterRepairPending(RuntimeError):
    """Startup must write a spawn-authority repair before its roster is known.

    Restart reconciliation reaps a pre-inception reservation whose producer
    died, retires a provisional witness nobody owns, and retires an expired or
    ``retiring`` one. Each decision takes a producer lock or writes a marker,
    and its outcome changes which rows load, so a reader that must not write
    cannot know the roster until a startup has made it.
    """


def restart_terminal_authority_witnesses(
    records: tuple[SpawnAuthorityWitness, ...],
) -> list[SpawnAuthorityWitness]:
    """Witnesses restart reconciliation retires before it repairs the roster.

    A ``retiring`` witness, and an active one whose signed TTL has run out.
    """

    return [
        witness
        for witness in records
        if witness.state == "retiring"
        or (
            witness.active
            and witness.mandate.ttl_seconds > 0
            and remaining_spawn_ttl_seconds(
                witness.mandate.created_at,
                witness.mandate.ttl_seconds,
            )
            <= 0
        )
    ]


def repair_restart_roster(
    config: MultiAgentConfig,
    *,
    denials: tuple[PendingSpawnAuthority | SpawnAuthorityWitness, ...],
    records: tuple[SpawnAuthorityWitness, ...],
    registry: SpawnAuthorityRegistry,
    base_data_dir: Path,
    runtime_env: Mapping[str, str],
) -> tuple[MultiAgentConfig, bool]:
    """Repair a copy of ``config`` against durable spawn authority.

    ``denials`` are the pre-inception reservations and provisional witnesses
    whose rows must not load. Of ``records``, an active witness restores the
    row of a child a crash left out of ``multi_agent.toml``, and a terminal one
    drops the row its own retired identity still occupies. The copy is
    validated against the host's path context, ``base_data_dir`` and
    ``runtime_env``. Returns it and whether it differs from ``config``; the
    caller decides whether to persist it.

    Raises:
        StartupRosterError: A witness or reservation claims more than one row,
            or an active witness conflicts with the row in its slot.
        ValueError: The repaired roster is invalid.
    """

    reconciled = config.model_copy(deep=True)
    changed = False
    for reservation in denials:
        matching = [
            name
            for name, candidate in reconciled.agents.items()
            if name.casefold() == reservation.child_name.casefold()
            or (
                isinstance(candidate, LocalAgentConfig)
                and registry.same_data_slot(
                    candidate,
                    reservation.config,
                )
            )
        ]
        if len(matching) > 1:
            raise StartupRosterError(
                "Uncommitted spawn authority has an ambiguous startup registration"
            )
        if matching:
            del reconciled.agents[matching[0]]
            changed = True
    for witness in records:
        matching = [
            name
            for name, candidate in reconciled.agents.items()
            if name.casefold() == witness.child_name.casefold()
            or (
                isinstance(candidate, LocalAgentConfig)
                and registry.same_data_slot(
                    candidate,
                    witness.config,
                )
            )
        ]
        if len(matching) > 1:
            raise StartupRosterError(
                "Host spawn witness has an ambiguous startup registration"
            )
        if not witness.active:
            if not matching:
                continue
            existing_name = matching[0]
            existing_config = reconciled.agents[existing_name]
            # A finalized DID must not suppress a legitimate replacement
            # that an operator has incepted under the old name or data
            # directory. Bind destructive reconciliation to the immutable
            # local birth record, just as runtime offboarding does.
            if not isinstance(existing_config, LocalAgentConfig):
                continue
            resolved_dir = existing_config.resolve_data_dir(base_data_dir)
            try:
                anchored_did = read_anchor_agent_did_sync(
                    str(resolved_dir),
                    mode=AgentDIDLookupMode.INSPECTION,
                )
            except Exception as exc:
                # The row cannot be proven to belong to this terminal DID,
                # so fail closed by leaving it untouched. Normal batch
                # initialization will isolate a missing/unreadable identity
                # to this tenant instead of making roster reconciliation a
                # fleet-wide startup gate.
                logger.warning(
                    "Could not verify terminal spawn witness %r against its "
                    "startup registration; preserving the row: %s",
                    witness.child_name,
                    exc,
                )
                continue
            if anchored_did != witness.child_did:
                continue
            del reconciled.agents[existing_name]
            changed = True
            continue
        if matching:
            existing_name = matching[0]
            existing_config = reconciled.agents[existing_name]
            if (
                existing_name.casefold() != witness.child_name.casefold()
                or not isinstance(existing_config, LocalAgentConfig)
                or not registry.same_data_slot(
                    existing_config,
                    witness.config,
                )
            ):
                raise StartupRosterError(
                    "Host spawn witness conflicts with the startup roster"
                )
            continue
        reconciled.agents[witness.child_name] = witness.config.model_copy(
            deep=True
        )
        changed = True
    type(reconciled).model_validate(reconciled.model_dump())
    # Registry-first spawn persistence can leave an active child absent
    # from multi_agent.toml after a crash. Validate the repaired, effective
    # roster against this host's original path context before persisting it
    # or allowing the server to create Hold custody. Model validation alone
    # has no runtime base/environment with which to resolve this relation.
    reconciled.validate_host_custody_paths(
        base_dir=base_data_dir,
        runtime_env=runtime_env,
    )
    return reconciled, changed


async def required_cold_authority_names(
    config: MultiAgentConfig,
    *,
    authority_records: tuple[SpawnAuthorityWitness, ...],
    loaded_dids: frozenset[str],
    base_data_dir: Path,
    master_key: str | None = None,
) -> frozenset[str]:
    """Find cold ancestors that active signed children require at boot.

    ``autostart=false`` remains the operator's durable policy.  This only
    widens the effective boot set when an explicitly active descendant
    cannot verify or publish without that ancestor in memory.

    ``loaded_dids`` are identities already in memory, which need no cold
    boot. A cold candidate's identity is read, never written: an
    ``INSPECTION`` anchor read, and its verified aliases decrypted with
    ``master_key`` (``None`` reads ``KESTREL_DATA_KEY`` from this process).

    Raises:
        StartupRosterError: Two cold registrations claim one required parent.
    """

    active_records = tuple(
        witness for witness in authority_records if witness.active
    )
    if not active_records:
        return frozenset()

    config_names = {
        name.casefold(): name
        for name, candidate in config.agents.items()
        if isinstance(candidate, LocalAgentConfig)
    }
    by_child_did = {witness.child_did: witness for witness in active_records}
    frontier: list[str] = []
    for witness in active_records:
        name = config_names.get(witness.child_name.casefold())
        if name is None:
            continue
        candidate = config.agents[name]
        if isinstance(candidate, LocalAgentConfig) and candidate.autostart:
            frontier.append(witness.child_did)
    if not frontier:
        return frozenset()

    required_parent_dids: set[str] = set()
    while frontier:
        child_did = frontier.pop()
        witness = by_child_did.get(child_did)
        if witness is None or witness.parent_did in loaded_dids:
            continue
        parent_did = witness.parent_did
        if parent_did in required_parent_dids:
            continue
        required_parent_dids.add(parent_did)
        if parent_did in by_child_did:
            frontier.append(parent_did)

    required_names: set[str] = set()
    unresolved_root_dids = set(required_parent_dids)
    for parent_did in required_parent_dids:
        parent_witness = by_child_did.get(parent_did)
        if parent_witness is None:
            continue
        unresolved_root_dids.discard(parent_did)
        name = config_names.get(parent_witness.child_name.casefold())
        if name is None:
            continue
        candidate = config.agents[name]
        if isinstance(candidate, LocalAgentConfig) and not candidate.autostart:
            required_names.add(name)

    if not unresolved_root_dids:
        return frozenset(required_names)

    witnessed_names = {
        witness.child_name.casefold() for witness in active_records
    }
    matched_roots: dict[str, str] = {}
    for name, candidate in config.agents.items():
        if (
            not isinstance(candidate, LocalAgentConfig)
            or candidate.autostart
            or name.casefold() in witnessed_names
        ):
            continue
        try:
            resolved_dir = candidate.resolve_data_dir(base_data_dir)
            anchored_did = await read_anchor_agent_did(
                str(resolved_dir),
                mode=AgentDIDLookupMode.INSPECTION,
            )
        except Exception:
            logger.debug(
                "Cold startup candidate %r could not be read while "
                "resolving authority dependencies",
                name,
                exc_info=True,
            )
            continue
        bound_dids = frozenset({anchored_did})
        if anchored_did not in unresolved_root_dids:
            try:
                from kestrel_sovereign.identity.runtime_identity import (
                    load_agent_identity,
                )
                from kestrel_sovereign.identity.signing import get_key_id

                legacy_key_id = (
                    None
                    if anchored_did.startswith("did:web:")
                    else get_key_id(anchored_did)
                )
                identity = await asyncio.to_thread(
                    load_agent_identity,
                    legacy_key_id,
                    storage_dir=resolved_dir,
                    master_key=master_key,
                )
                bound_dids = _identity_bound_dids(anchored_did, identity)
            except Exception:
                logger.debug(
                    "Cold startup candidate %r could not load its verified "
                    "identity aliases while resolving authority dependencies",
                    name,
                    exc_info=True,
                )
                continue
        matched_dids = bound_dids.intersection(unresolved_root_dids)
        if not matched_dids:
            continue
        for matched_did in matched_dids:
            previous = matched_roots.get(matched_did)
            if previous is not None:
                raise StartupRosterError(
                    "Cold authority parent has ambiguous startup registrations"
                )
            matched_roots[matched_did] = name
        required_names.add(name)

    return frozenset(required_names)


def startup_roster_candidates(
    config: MultiAgentConfig,
    *,
    required_cold_names: frozenset[str],
    base_data_dir: Path,
) -> tuple[tuple[str, LocalAgentConfig], ...]:
    """The local registrations a load of ``config`` starts, in config order.

    Every ``autostart`` row and every cold ancestor in ``required_cold_names``,
    less a spawned child whose identity-bound retirement marker denies its
    boot. A remote registration, and an ``autostart=false`` one no active
    child needs, is not started.
    """

    selected: list[tuple[str, LocalAgentConfig]] = []
    for name, agent_cfg in config.agents.items():
        if not isinstance(agent_cfg, LocalAgentConfig):
            logger.info(f"Skipping remote agent '{name}' (not supported in-process)")
            continue
        if not agent_cfg.autostart and name not in required_cold_names:
            logger.info(f"Skipping agent '{name}' (autostart=false)")
            continue
        if spawn_retirement_denies_startup(agent_cfg.resolve_data_dir(base_data_dir)):
            continue
        selected.append((name, agent_cfg))
    return tuple(selected)


async def read_startup_roster(
    config: MultiAgentConfig,
    *,
    base_data_dir: Path,
    runtime_env: Mapping[str, str],
) -> tuple[str, ...]:
    """Name the agents a host started on ``config`` would start, writing nothing.

    The selection host startup makes before any agent initializes, for a host
    with nothing loaded yet: ``config``, the registry as loaded, reconciled
    against the durable spawn authority below ``base_data_dir``
    (:func:`repair_restart_roster`), then its ``autostart`` rows and each cold
    ancestor an active signed child needs (:func:`required_cold_authority_names`),
    less a durably retired child (:func:`startup_roster_candidates`).
    ``runtime_env`` is the environment the host runs with: it validates the
    repaired roster and holds the key that decrypts a cold candidate's
    identity.

    Raises:
        StartupRosterRepairPending: Startup must write a spawn-authority
            repair first, and its outcome decides the roster.
        StartupRosterError: Host startup would refuse this roster.
        OSError, ValueError, TypeError: The spawn authority registry cannot be
            read, or the repaired roster is invalid, as at startup.
    """

    base = Path(base_data_dir).expanduser().resolve()
    registry = SpawnAuthorityRegistry(base)
    records = registry.records()
    pending = registry.pending()
    provisional = tuple(
        witness
        for witness in records
        if witness.active and not witness.mandate.authority_committed
    )
    terminal = restart_terminal_authority_witnesses(records)
    if pending or provisional or terminal:
        raise StartupRosterRepairPending(
            "the host's spawn authority holds "
            f"{len(pending)} interrupted spawn reservation(s), "
            f"{len(provisional)} uncommitted spawn(s) and {len(terminal)} "
            "expired or retiring spawned agent(s), which the next host startup "
            "repairs before it chooses which agents to start"
        )
    reconciled, _changed = repair_restart_roster(
        config,
        denials=(),
        records=records,
        registry=registry,
        base_data_dir=base,
        runtime_env=runtime_env,
    )
    required = await required_cold_authority_names(
        reconciled,
        authority_records=records,
        loaded_dids=frozenset(),
        base_data_dir=base,
        master_key=runtime_env.get("KESTREL_DATA_KEY") or None,
    )
    return tuple(
        name
        for name, _agent_cfg in startup_roster_candidates(
            reconciled,
            required_cold_names=required,
            base_data_dir=base,
        )
    )


@dataclass
class _HostContextPublicationState:
    """Shared host registry generation observed by initializing agents."""

    registry: object | None = None
    generation: int = 0
    service_resolver: object | None = None


class AgentManager:
    """In-process multi-agent manager.

    Holds multiple KestrelAgent instances keyed by name.
    Each agent gets its own LLMService (mutable model preference state)
    and its own storage (SQLite file or Postgres with agent_id isolation).
    """

    def __init__(
        self,
        base_data_dir: Optional[Path] = None,
        *,
        startup_config_path: Optional[Path] = None,
        startup_roster_source_path: Optional[Path] = None,
        startup_runtime_env: Optional[Mapping[str, str]] = None,
        startup_roster_enabled: bool = True,
        hosted_telegram_route_attestation_resolver_factory: Optional[
            Callable[[str, str, LocalAgentConfig], object]
        ] = None,
        hosted_isolated_runtime_lifecycle_policy_factory: Optional[
            Callable[
                [str, str, LocalAgentConfig],
                HostedIsolatedRuntimeLifecyclePolicy | None,
            ]
        ] = None,
        shared_postgres_backend: object | None = None,
        execution_custody_factory: Callable[[str, str, LocalAgentConfig], object | None] | None = None,
        hold_store: object | None = None,
        mcp_oauth_host_policy: MCPOAuthHostPolicy | None = None,
    ):
        self._validate_shared_postgres_backend(shared_postgres_backend)
        self._agents: dict[str, KestrelAgent] = {}
        self._hold_store = hold_store
        self._agent_names: dict[str, str] = {}  # agent_id -> name (reverse lookup)
        self._parent_children: dict[str, list[str]] = {}  # parent_did -> [child_name]
        self._child_mandates: dict[str, SpawnMandate] = {}  # child_name -> mandate
        # Legacy unsigned lineage is restrictive attribution, not a grant of
        # parental authority. Keep it explicit so restored children cannot be
        # mistaken for unrestricted roots merely because no mandate was cached.
        self._non_governing_spawn_lineage: set[str] = set()
        # child_name -> (DelegatedWallet, parent_wallet) for budgeted children, so
        # termination can release the unspent hold back to the parent (#2113).
        self._child_budgets: dict[str, tuple] = {}
        self._base_data_dir = (base_data_dir or Path.cwd()).expanduser().resolve()
        self._startup_runtime_env = dict(
            os.environ if startup_runtime_env is None else startup_runtime_env
        )
        self._spawn_authority_registry = SpawnAuthorityRegistry(self._base_data_dir)
        if type(startup_roster_enabled) is not bool:
            raise TypeError("startup_roster_enabled must be a bool")
        self._startup_roster_enabled = startup_roster_enabled
        configured_roster = (
            startup_config_path
            if startup_config_path is not None
            else self._base_data_dir / "multi_agent.toml"
        )
        configured_roster = Path(configured_roster).expanduser()
        self._startup_active_roster_source_path = configured_roster.absolute()
        source_roster = (
            startup_roster_source_path
            if startup_roster_source_path is not None else configured_roster
        )
        self._startup_roster_source_path = Path(source_roster).expanduser().absolute()
        self._startup_config_path = (
            configured_roster.resolve()
            if startup_roster_enabled and configured_roster.is_file()
            else None
        )
        self._host_context_clause_registry = None
        self._host_service_resolver = None
        self._host_context_publication_gate: asyncio.Event | None = None
        self._mcp_oauth_host_policy = mcp_oauth_host_policy
        self._host_context_publication_state = _HostContextPublicationState()
        # A multi-agent host owns one mutable isolated-feature root.  The
        # per-agent namespace is derived below from the stable DID rather than
        # accepting the routing name as a path component.
        self._isolated_runtime_root = self._base_data_dir / "isolated_feature_runtime"
        # Host-owned, agent-scoped Telegram route evidence is injected before
        # feature initialization. No request payload can select this resolver.
        self._hosted_telegram_route_attestation_resolver_factory = (
            hosted_telegram_route_attestation_resolver_factory
        )
        self._hosted_isolated_runtime_lifecycle_policy_factory = (
            hosted_isolated_runtime_lifecycle_policy_factory
        )
        # The server owns this backend and closes it only after the manager has
        # terminally drained every child. Each hosted child gets the exact same
        # operational pool and delegates advisory sessions back to this owner.
        self._shared_postgres_backend = shared_postgres_backend
        self._execution_custody_factory = execution_custody_factory
        self._unpublished_llm_owners: dict[str, UnpublishedLLMOwner] = {}
        self._lock = asyncio.Lock()
        # Inbound hosted A2A verification/authorization/task persistence holds
        # a shared reader lease from DID resolution through create_task.
        # Registration, onboarding, policy replacement, and removal take the
        # exclusive writer lease, so no request can commit work against a
        # sender or recipient topology that changed after its trust decision.
        # Independent recipients can nevertheless verify and persist together.
        self._a2a_lifecycle_lock = AsyncReaderWriterLock()
        self._a2a_policy_generation = 0
        self._a2a_hosted_policies: dict[str, A2AHostedPolicy] = {}
        # Registration captures the current epoch before initialization and
        # verifies it again while publishing, so an initializer that races a
        # fleet shutdown can never publish after the shutdown sweep observed
        # an empty fleet.  This is intentionally separate from the temporary
        # reaper-handoff seal below: it fences publication for one fleet sweep
        # without changing the manager's established reuse semantics.
        self._agent_registration_shutdown_epoch = 0
        self._agent_registration_sealed = False
        # Name admission is intentionally independent of published routing.
        # ``_agents`` cannot represent a create/load that has entered inception
        # or feature initialization, so using it as the duplicate guard lets
        # two same-name operations initialize independently and the loser
        # overwrite the winner's routing/reverse mapping.  The admission stays
        # owned until publication or terminal rollback completes.
        self._agent_operations: dict[str, AgentOperationAdmission] = {}
        # A verified agent can run wake-capable ready hooks before routing is
        # published. Preserve its exact DID/name/object binding across that
        # private window so control features see the same spawn depth ceiling
        # they will have after ``_register_agent`` commits.
        self._prepared_agent_names: dict[str, tuple[str, KestrelAgent]] = {}
        # Fence public routing before expiry or fallible protocol retirement.
        # Original instances remain privately owned in the topology maps and
        # are reachable through _get_agent_for_lifecycle until cleanup settles.
        self._fenced_agent_routes: dict[str, KestrelAgent] = {}
        # A standalone root whose spawn tree ``shutdown_spawn_authority_tree``
        # stopped, until ``restore_spawn_authority_tree`` restores it. The
        # root's own shutdown is under way, so it is not a live creditor: a
        # delegated refund deferred past that point stays owed, never paid
        # into its closing wallet (#4328).
        self._stopped_spawn_roots: list[KestrelAgent] = []
        # A deadline may have to abandon the *wait*, never the work owner. Keep
        # cancellation-resistant admission tasks strongly owned until they
        # actually settle, then consume their terminal outcome.
        self._expired_admission_operations: set[asyncio.Task] = set()
        # Deadline racing runs an admission await in a child task. Preserve
        # the parent operation identity so a ready hook that requests its own
        # removal is treated as the spawn owner, not as an unrelated remover
        # that must join the very spawn awaiting that hook.
        self._admission_delegate_tasks: dict[
            asyncio.Task, AgentOperationAdmission
        ] = {}
        # A timed-out agent is no longer routable, but its exact shutdown task
        # may still own an active durable cognition delivery and its storage.
        # Retain those tasks independently of ``_agents`` so removal/restart
        # has a finite control-plane bound without abandoning durable state.
        self._quarantined_shutdown_reapers: dict[str, QuarantinedShutdownReaper] = {}
        # The loop time after which the terminal drain cancels the remote
        # work a quarantined shutdown still waits on (#4028). The server arms
        # it from the host shutdown budget; None waits without a budget.
        self._shutdown_remote_work_deadline: Optional[float] = None
        # One strongest native receipt survives bounded metadata eviction and
        # task-graph retirement; it is not an operator-facing error string.
        self._quarantined_shutdown_control: BaseException | None = None
        # Completed asyncio tasks retain their coroutine frames and exception
        # tracebacks. Keep only bounded metadata after either safe completion
        # or an unsafe failure; active cleanup alone owns a live task.
        self._quarantined_shutdown_history: deque[QuarantinedShutdownHistory] = deque(
            maxlen=_QUARANTINED_SHUTDOWN_HISTORY_LIMIT
        )
        # Unsafe outcomes remain operator-visible until explicit process/host
        # remediation, but retain only strings/timestamps — never the finished
        # task or its traceback-bearing coroutine frame.
        self._unsafe_quarantined_shutdown_failures: dict[
            str, QuarantinedShutdownHistory
        ] = {}
        self._unsafe_quarantined_shutdown_failure_evictions = 0
        self._unsafe_quarantined_shutdown_failure_evictions_acknowledged_through = 0
        # The bounded failure history can evict individual unsafe records.
        # Once that happens, retaining every evicted routing name would itself
        # be unbounded.  Reserve *all* reuse until aggregate eviction evidence
        # is acknowledged instead: this is deliberately conservative, but it
        # is fixed-size and cannot silently reuse a name whose exact unsafe
        # cleanup evidence was discarded.
        self._unsafe_quarantined_shutdown_failure_overflow_reserved = False
        self._next_shutdown_reaper_id = 0
        # Ordinary stop-then-release cleanup is normally joined by the DELETE
        # that started it.  It still becomes removal-owned work immediately
        # after routing withdrawal, however, so a concurrent terminal drain
        # must be able to join it too.  Keep active tasks only until they
        # settle, but retain bounded metadata for an unsafe result: a release
        # can fail while a drain is blocked acquiring ``_lock`` and must not
        # become an implicit terminal success before that drain linearizes.
        self._inflight_removal_budget_releases: dict[
            str, InflightRemovalBudgetRelease
        ] = {}
        # This is the admission index.  Every owner that reaches a release for
        # one child while ``_lock`` is held must receive this *exact* task;
        # starting a second refund while the first override is suspended can
        # otherwise credit the same delegated allocation twice.
        self._inflight_removal_budget_releases_by_child: dict[
            str, InflightRemovalBudgetRelease
        ] = {}
        # Secure tenant-tree deletion runs in a worker after the agent is
        # stopped. It is admitted while ``_lock`` still linearizes removal,
        # then awaited only after every manager/A2A/scheduler lock is released.
        # A concurrent terminal drain therefore owns the exact worker even if
        # the administrative caller times out or is cancelled.
        self._inflight_runtime_offboardings: dict[int, InflightRuntimeOffboarding] = {}
        self._unsafe_removal_budget_release_failures: dict[
            str, UnsafeRemovalBudgetReleaseFailure
        ] = {}
        self._unsafe_removal_budget_release_failure_evictions = 0
        self._unsafe_removal_budget_release_failure_evictions_acknowledged_through = 0
        self._next_removal_budget_release_id = 0
        # A quarantined reaper is normally an intentional escape hatch for a
        # bounded single-agent DELETE. A terminal drain temporarily seals all
        # removal-cleanup admissions so every reaper *and ordinary budget
        # release* admitted before its linearization point is visible to that
        # drain. The separate drain lock makes that temporary seal exclusive:
        # one drain cannot reopen admissions beneath another drain that still
        # owns the terminal boundary.
        self._quarantined_shutdown_handoffs_sealed = False
        self._quarantined_shutdown_handoffs_open = asyncio.Event()
        self._quarantined_shutdown_handoffs_open.set()
        self._quarantined_shutdown_drain_lock = asyncio.Lock()
        # Reserved-port allocator (#1729 → #2358 codex rounds 4-6). A bare
        # monotonic counter avoided unload-reuse but couldn't express "this
        # port is taken by the HOST" without starving every port below it.
        # Reservations are NEVER removed (an unloaded agent's port stays
        # reserved — the #1729 guarantee); allocation scans for the first
        # free in-range port instead of incrementing.
        self._reserved_ports: set[int] = set()
        self._port_scan_start = 8801
        # Hard cap on dynamically-spawned agents so a runaway spawn loop can't
        # exhaust ports / resources (#1729).
        self._max_spawned_agents = int(os.environ.get("KESTREL_MAX_SPAWNED_AGENTS", "64"))
        # Bound cold-start parallelism so larger fleets gain overlap without
        # stampeding provider SDK initialization or exhausting DB descriptors.
        self._init_concurrency = max(
            1, int(os.environ.get("KESTREL_AGENT_INIT_CONCURRENCY", "4"))
        )
        # In-flight spawns whose mandate isn't registered yet (counts toward the
        # cap under the lock so concurrent spawns can't race past it).
        self._pending_spawns = 0
        self._rejected_spawn_slot_waiters: set[asyncio.Future[None]] = set()
        # Terminal parent removal snapshots a complete descendant tree only
        # after joining every earlier parent-owned spawn.  A per-owner token
        # keeps the exclusion closed until all overlapping finalizers settle.
        self._terminal_descendant_spawn_fences: dict[str, set[int]] = {}
        self._terminal_descendant_spawn_fence_members: dict[int, set[str]] = {}
        self._next_terminal_descendant_spawn_fence_nonce = 0
        # Per-agent initialization failures recorded by load_from_config so
        # the FastAPI lifespan can surface them via /health (#377 lifecycle
        # hardening for multi-agent boot).
        self._init_failures: list[tuple[str, Exception]] = []
        # A host scheduler needs a DID map for cold agents too.  A missing
        # local identity for an explicitly non-autostart agent is operationally
        # useful information, but must not roll back unrelated healthy agents.
        self._cold_scheduler_identity_failures: list[tuple[str, Exception]] = []
        # Scheduler authority is a *live desired-state registry*, not a frozen
        # copy of multi_agent.toml.  A host scheduler may wake a cold agent long
        # after startup, while DELETE is an administrative decision that must
        # take effect immediately even though the startup config remains on
        # disk for an intentional future restart.
        self._scheduler_authority_by_did: dict[
            str, tuple[str, LocalAgentConfig]
        ] = {}
        self._scheduler_authority_by_name: dict[str, str] = {}
        # Execution scope is intentionally separate from config authority:
        # dynamic registration publishes config first, activates the durable
        # protocol row second, then becomes visible to the host runner.
        self._scheduler_execution_scope: set[str] = set()
        self._scheduler_revoked_names: set[str] = set()
        self._scheduler_revoked_dids: set[str] = set()
        # Set only by the shared-PostgreSQL server topology before loading any
        # agents. SchedulerFeature then omits its agent-scoped polling runner;
        # the host runner is the sole executor and shares this manager's live
        # authority/lifecycle locks.
        self._scheduler_polling_managed_by_host = False
        # Private candidates undergoing app-owned integration. This staging
        # map is never consulted by routing/list APIs; it exists only so the
        # onboarding hook can install an A2A policy before publication.
        self._onboarding_agents: dict[str, KestrelAgent] = {}
        # Constructed hosted candidates remain private while a startup batch
        # initializes. Their locally loaded identity keys may verify a child's
        # signature during the early boot preflight, but they are never valid
        # parent authority for projection/publication until routed normally.
        self._initializing_agents: dict[str, KestrelAgent] = {}
        # A signed cold child consumes its fleet-cap slot as soon as preflight
        # verifies the receipt. The reservation is private (not governance or
        # routing authority) and is converted into projected authority only
        # after its parent is normally published.
        self._preflight_spawn_reservations: dict[
            str, tuple[KestrelAgent, str]
        ] = {}
        # The hosted executor and DELETE share this lock.  It is deliberately
        # exposed through ``scheduler_lifecycle_lock`` rather than having each
        # caller manufacture a private lock, which was the race allowing a
        # frozen scheduler map to resurrect a deleted tenant.
        self._scheduler_lifecycle_locks: dict[str, AsyncReaderWriterLock] = {}
        # The server owns app-level registration work (A2A resolver, feature
        # routes, and static assets).  It installs this hook before loading the
        # configured fleet so a scheduler cold wake cannot bypass onboarding.
        self._agent_registration_hook: Optional[
            Callable[
                [str, KestrelAgent],
                Awaitable[Optional[Callable[[], Awaitable[None]]]],
            ]
        ] = None
        # Process-wide invocation ownership must be installed before feature
        # initialization can start scheduler/signal work.  This synchronous
        # seam is deliberately earlier than app onboarding/publication.
        self._agent_pre_initialize_hook: Optional[
            Callable[[str, KestrelAgent], None]
        ] = None
        # Shared-PostgreSQL hosts install this after the long-lived scheduler
        # storage is ready. It durably prepares a runtime-created DID and
        # returns an async rollback for state seeded before onboarding commits.
        self._scheduler_tenant_registration_hook: Optional[
            Callable[
                [str, str, LocalAgentConfig],
                Awaitable[Optional[Callable[[], Awaitable[None]]]],
            ]
        ] = None
        # LocalAgentConfig per agent created at runtime via create_agent —
        # consumed by the create-agent endpoint to persist registrations.
        self._created_configs: dict[str, "LocalAgentConfig"] = {}
        # A persistent spawn keeps consuming fleet capacity while it is cold or
        # intentionally stopped: its startup registration will publish it again
        # on the next host boot.  Key by canonical name and exact DID so a
        # same-name replacement cannot inherit or retire the reservation.
        self._persistent_spawn_registrations: dict[str, tuple[str, str]] = {}
        # Exact restart and cleanup witnesses for a persistent registration.
        # These remain capability-neutral: they can block orphaning or finish
        # an already-authorized offboard, but never appear in peer-governance
        # queries unless the signed receipt is reverified against a live parent.
        self._persistent_spawn_parent_dids: dict[str, tuple[str, str]] = {}
        self._persistent_spawn_mandates: dict[str, SpawnMandate] = {}
        self._persistent_spawn_configs: dict[
            str, tuple[str, LocalAgentConfig]
        ] = {}
        self._persistent_spawn_offboarding: set[tuple[str, str]] = set()
        self._created_agent_persistence_hook: Optional[
            Callable[
                [str, LocalAgentConfig, StartupAuthorityChain],
                Awaitable[None],
            ]
        ] = None
        # Config-driven hosts install the inverse of the persistence hook.
        # Persistent spawned children must pass through it before destructive
        # runtime offboarding, or their startup registration would resurrect
        # the deleted runtime on the next host boot.
        self._created_agent_registration_removal_hook: Optional[
            Callable[
                [str, str],
                Awaitable[Optional[Callable[[], Awaitable[None]]]],
            ]
        ] = None

    @staticmethod
    def _validate_shared_postgres_backend(backend: object | None) -> None:
        if backend is None:
            return
        from kestrel_sovereign.storage.db.postgres import PostgresBackend

        if not isinstance(backend, PostgresBackend):
            raise TypeError("shared_postgres_backend must be a PostgresBackend")
        if not backend.is_connected:
            raise ValueError("shared_postgres_backend must already be connected")

    def bind_shared_postgres_backend(self, backend: object) -> None:
        """Bind the server-owned pool before any hosted child can initialize."""

        self._validate_shared_postgres_backend(backend)
        if self._shared_postgres_backend is not None:
            if self._shared_postgres_backend is backend:
                return
            raise RuntimeError("shared PostgreSQL backend is already bound")
        if self._agents or self._agent_operations or self._initializing_agents:
            raise RuntimeError(
                "shared PostgreSQL backend must be bound before agent initialization"
            )
        self._shared_postgres_backend = backend

    def _execution_custody_for_agent(self, name: str, did: str, config: LocalAgentConfig):
        """Resolve trusted custody before boot; never discard a bound pool owner.

        Hosts with independent per-agent generations should pass an unbound
        operational pool plus this factory. A bound shared backend cannot be
        silently replaced by a different per-agent admission.
        """
        from kestrel_sovereign.execution_custody import (
            ExecutionAuthorityError,
            ExecutionCustody,
        )

        retained = getattr(self._shared_postgres_backend, "_execution_custody", None)
        custody = (
            self._execution_custody_factory(name, did, config)
            if self._execution_custody_factory is not None else retained
        )
        if custody is not None and not isinstance(custody, ExecutionCustody):
            raise TypeError("agent execution custody factory must return ExecutionCustody")
        if retained is not None and custody is not retained:
            raise ExecutionAuthorityError("AgentManager cannot discard shared-backend execution custody")
        if custody is not None:
            custody.require_work()
        return custody

    def bind_hold_store(self, store: object) -> None:
        """Bind durable Hold admission before any hosted agent initializes."""

        if store is None:
            raise TypeError("hold_store must be a concrete store")
        if self._hold_store is not None:
            if self._hold_store is store:
                return
            raise RuntimeError("Hold store is already bound")
        if self._agents or self._agent_operations or self._initializing_agents:
            raise RuntimeError("Hold store must be bound before agent initialization")
        self._hold_store = store

    def _load_startup_config(self, config_path: Path) -> MultiAgentConfig:
        """Reload a roster using the same runtime context as initial startup."""

        return MultiAgentConfig.from_file(
            config_path,
            runtime_env=self._startup_runtime_env,
            runtime_base=self._base_data_dir,
        )

    def _current_agent_feature_profile(
        self, name: str, fallback_features: Optional[set[str]] = None,
    ) -> Optional[set[str]]:
        """Read the roster profile that the next hosted startup will use."""
        path = self._startup_roster_source_path
        try:
            path.lstat()
        except FileNotFoundError:
            if path == self._startup_active_roster_source_path:
                if self._startup_config_path is None:
                    return fallback_features
                raise ValueError("Startup roster disappeared after this host began") from None
            path = self._startup_active_roster_source_path
            try:
                path.lstat()
            except FileNotFoundError:
                if self._startup_config_path is None:
                    return fallback_features
                raise ValueError("Startup roster disappeared after this host began") from None
        roster = self._load_startup_config(path)
        config = roster.agents.get(name)
        if not isinstance(config, LocalAgentConfig):
            raise ValueError(f"Agent {name!r} is not a local entry in the startup roster")
        return set(config.features) if config.features is not None else None

    def _isolated_runtime_scope(self, agent_did: str) -> tuple[Path, str]:
        """Return this host's canonical mutable runtime scope for one agent.

        DIDs are stable across an agent rename, but their punctuation is not a
        portable directory name.  A SHA-256 namespace is deterministic,
        traversal-free, and collision-resistant, while KestrelAgent still
        performs the authoritative root-containment validation.
        """
        from kestrel_sovereign.features.isolated_runtime import (
            derive_isolated_runtime_namespace,
        )

        return (
            self._isolated_runtime_root,
            derive_isolated_runtime_namespace(agent_did),
        )

    @staticmethod
    def _hosted_agent_runtime_factory_configured(
        db_backend: str,
        database_url: Optional[str],
    ) -> bool:
        """Mirror the factory condition that supplies an explicit PG scope."""

        return db_backend.lower() == "postgres" and bool(database_url)

    def set_agent_registration_hook(
        self,
        hook: Optional[
            Callable[
                [str, KestrelAgent],
                Awaitable[Optional[Callable[[], Awaitable[None]]]],
            ]
        ],
    ) -> None:
        """Install the host-owned onboarding hook for every future register.

        The hook is intentionally an async contract: a cold scheduler wake
        does not return an agent to the executor until its host integrations
        are ready.  Existing loaded agents are handled by the normal startup
        pass; callers installing a hook before ``load_from_config`` cover both
        initial and dynamic registration through this one seam.
        """
        self._agent_registration_hook = hook

    def set_created_agent_persistence_hook(
        self,
        hook: Optional[
            Callable[
                [str, LocalAgentConfig, StartupAuthorityChain],
                Awaitable[None],
            ]
        ],
    ) -> None:
        """Install the config-registry commit used by persistent runtime agents.

        The manager supplies the exact verified direct-parent-to-root chain.
        Config-backed hooks must prove every entry is already restart-registered
        before adding the child; otherwise a successful response would create a
        durable orphan on the next cold boot.
        """

        self._created_agent_persistence_hook = hook

    async def persist_created_agent_registration(self, name: str) -> None:
        """Commit one created agent to the startup registry when configured.

        Auto-discovered deployments intentionally have no hook: their durable
        identity directory is the startup registry. Config-file deployments
        install a hook and its failure is authoritative—callers must not promise
        restart durability until it returns.
        """

        hook = self._created_agent_persistence_hook
        async with self.a2a_execution_lease():
            relations = await self._verified_spawn_relations_under_lease()
            async with self._lock:
                config = self._created_configs.get(name)
                if config is None:
                    raise RuntimeError(
                        f"Created agent {name!r} has no published startup configuration"
                    )
                published_name, agent = self._published_agent_binding(name)
                child_did = _loaded_agent_did(agent) if agent is not None else None
                mandate = self._child_mandates.get(published_name or name)
                if (
                    not isinstance(child_did, str)
                    or not child_did
                    or not isinstance(mandate, SpawnMandate)
                    or mandate.child_did != child_did
                    or mandate.ttl_seconds > 0
                ):
                    raise RuntimeError(
                        "Persistent startup registration no longer names the exact "
                        "published spawned child"
                    )
                canonical_name = self._canonical_agent_name(published_name or name)
                authority_chain = self._restart_registration_authority_chain(
                    published_name or name,
                    child_did,
                    relations,
                )
                self._persistent_spawn_registrations[canonical_name] = (
                    published_name or name,
                    child_did,
                )
                self._persistent_spawn_parent_dids[canonical_name] = (
                    child_did,
                    relations[child_did][0],
                )
                self._persistent_spawn_mandates[canonical_name] = mandate
                self._persistent_spawn_configs[canonical_name] = (
                    child_did,
                    config,
                )
            try:
                if hook is not None:
                    await hook(name, config, authority_chain)
            except BaseException:
                async with self._lock:
                    if self._persistent_spawn_registrations.get(canonical_name) == (
                        published_name or name,
                        child_did,
                    ):
                        self._persistent_spawn_registrations.pop(
                            canonical_name, None
                        )
                        self._persistent_spawn_parent_dids.pop(
                            canonical_name, None
                        )
                        self._persistent_spawn_mandates.pop(canonical_name, None)
                        self._persistent_spawn_configs.pop(canonical_name, None)
                raise

    async def _prepare_persistent_spawn_registration(
        self,
        *,
        admission: AgentOperationAdmission,
        child: KestrelAgent,
        mandate: SpawnMandate,
        verified_relations: dict[str, tuple[str, str]],
    ) -> tuple[str, str, str, LocalAgentConfig]:
        """Validate durable restart authority before its receipt becomes active.

        The caller owns the A2A lifecycle writer.  The candidate's signed edge
        is still provisional and therefore intentionally absent from
        ``verified_relations``; add only that exact proposed edge to the already
        verified ancestor forest.  Any configured persistence hook must finish
        here, while a crash still leaves an ``authority_committed=False`` host
        witness that startup reconciliation retires instead of restoring.
        """

        child_did = _loaded_agent_did(child)
        if (
            not isinstance(child_did, str)
            or not child_did
            or mandate.child_did != child_did
            or mandate.ttl_seconds > 0
        ):
            raise RuntimeError(
                "Persistent startup registration does not name the exact "
                "provisional spawned child"
            )
        config = admission.spawn_candidate_config
        if not isinstance(config, LocalAgentConfig):
            raise RuntimeError(
                "Persistent spawned child has no exact published startup configuration"
            )
        if child_did in verified_relations:
            raise SpawnAuthorityGraphError(
                "Persistent spawned child identity already has committed authority"
            )
        prospective_relations = dict(verified_relations)
        prospective_relations[child_did] = (
            mandate.parent_did,
            admission.name,
        )
        authority_chain = self._restart_registration_authority_chain(
            admission.name,
            child_did,
            prospective_relations,
        )
        hook = self._created_agent_persistence_hook
        if hook is not None:
            await hook(admission.name, config, authority_chain)
        return (
            self._canonical_agent_name(admission.name),
            admission.name,
            child_did,
            config,
        )

    def _commit_prepared_persistent_spawn_registration(
        self,
        prepared: tuple[str, str, str, LocalAgentConfig],
        mandate: SpawnMandate,
    ) -> None:
        """Publish process-local cleanup custody after durable commit succeeds."""

        canonical_name, child_name, child_did, config = prepared
        if (
            not mandate.authority_committed
            or mandate.child_did != child_did
            or mandate.ttl_seconds > 0
        ):
            raise RuntimeError(
                "Persistent spawned child changed before registration commit"
            )
        self._persistent_spawn_registrations[canonical_name] = (
            child_name,
            child_did,
        )
        self._persistent_spawn_parent_dids[canonical_name] = (
            child_did,
            mandate.parent_did,
        )
        self._persistent_spawn_mandates[canonical_name] = mandate
        self._persistent_spawn_configs[canonical_name] = (child_did, config)

    def _restart_registration_authority_chain(
        self,
        child_name: str,
        child_did: str,
        relations: dict[str, tuple[str, str]],
    ) -> StartupAuthorityChain:
        """Return the verified direct-parent-to-root restart witness.

        ``relations`` must come from
        :meth:`_verified_spawn_relations_under_lease`. The method intentionally
        refuses a missing edge instead of trusting ``_parent_children`` or the
        child's cached mandate: persistence is a new authority grant across a
        restart boundary.
        """

        relation = relations.get(child_did)
        if (
            relation is None
            or self._canonical_agent_name(relation[1])
            != self._canonical_agent_name(child_name)
        ):
            raise RuntimeError(
                "Persistent startup registration lacks a verified signed parent edge"
            )

        chain: list[tuple[str, str]] = []
        cursor = relation[0]
        visited: set[str] = set()
        while True:
            if cursor in visited:
                raise SpawnAuthorityGraphError(
                    "Signed spawn authority contains a cycle"
                )
            visited.add(cursor)
            parent_name = self._agent_names.get(cursor)
            parent = self._agents.get(parent_name) if parent_name is not None else None
            if (
                parent is None
                or _loaded_agent_did(parent) != cursor
                or self._agent_names.get(cursor) != parent_name
            ):
                raise RuntimeError(
                    "Persistent startup registration parent authority is no longer "
                    "published"
                )
            chain.append((parent_name, cursor))
            incoming = relations.get(cursor)
            if incoming is None:
                break
            incoming_mandate = self._child_mandates.get(incoming[1])
            if (
                not isinstance(incoming_mandate, SpawnMandate)
                or incoming_mandate.child_did != cursor
                or incoming_mandate.ttl_seconds > 0
            ):
                raise RuntimeError(
                    "Persistent startup registration has an ephemeral spawned "
                    "ancestor"
                )
            if (
                self._canonical_agent_name(incoming[1])
                != self._canonical_agent_name(parent_name)
            ):
                raise SpawnAuthorityGraphError(
                    "Signed spawn authority child routing changed during persistence"
                )
            cursor = incoming[0]
        return tuple(chain)

    async def rollback_unregistered_persistent_spawn(
        self,
        parent_did: str,
        child_name: str,
        *,
        expected_child_did: str,
    ) -> bool:
        """Destroy a persistent child whose startup registration never committed.

        This is deliberately narrower than ordinary destructive termination.  It
        exists only for the failure edge immediately after
        :meth:`persist_created_agent_registration` raises, where requiring the
        startup-registration removal hook would make the inverse impossible: no
        registration exists to remove.  The exact child DID prevents a stale
        persistence failure from deleting a same-name replacement.

        Persistence hooks must be transactional: returning means the registry
        commit happened; raising means it did not.  The server-owned hook uses an
        atomic ``os.replace`` save under a registry mutation lock.
        """

        if not isinstance(expected_child_did, str) or not expected_child_did:
            raise ValueError("expected_child_did must be a non-empty string")
        return await self.terminate_child(
            parent_did,
            child_name,
            offboard_runtime=True,
            _unregistered_persistent_spawn_expected_agent_id=(
                expected_child_did
            ),
        )

    def set_created_agent_registration_removal_hook(
        self,
        hook: Optional[
            Callable[
                [str, str],
                Awaitable[Optional[Callable[[], Awaitable[None]]]],
            ]
        ],
    ) -> None:
        """Install config CAS removal for destructive persistent offboarding."""

        self._created_agent_registration_removal_hook = hook

    def set_agent_pre_initialize_hook(
        self,
        hook: Optional[Callable[[str, KestrelAgent], None]],
    ) -> None:
        """Install host process authority before agent initialization."""

        self._agent_pre_initialize_hook = hook

    def set_scheduler_tenant_registration_hook(
        self,
        hook: Optional[
            Callable[
                [str, str, LocalAgentConfig],
                Awaitable[Optional[Callable[[], Awaitable[None]]]],
            ]
        ],
    ) -> None:
        """Install the host-owned dynamic scheduler protocol boundary."""

        self._scheduler_tenant_registration_hook = hook

    def a2a_lifecycle_lease(self) -> AsyncReaderWriterLock:
        """Return the exclusive hosted A2A topology mutation lease."""
        return self._a2a_lifecycle_lock

    def a2a_execution_lease(self):
        """Return a shared hosted A2A verification-and-commit lease."""

        return self._a2a_lifecycle_lock.read()

    def install_a2a_hosted_policy(
        self,
        recipient: object,
        *,
        resolver: object,
        authorizer: object,
        router: object,
        requester: object,
    ) -> A2AHostedPolicy:
        """Publish immutable recipient policy while holding the lifecycle lease."""
        recipient_id = _loaded_agent_did(recipient)
        name = (
            self._agent_names.get(recipient_id)
            if isinstance(recipient_id, str)
            else None
        )
        if name is None:
            staged_names = [
                candidate_name
                for candidate_name, candidate in self._onboarding_agents.items()
                if candidate is recipient
            ]
            if len(staged_names) == 1:
                name = staged_names[0]
        if (
            not isinstance(recipient_id, str)
            or not recipient_id
            or not isinstance(name, str)
            or self._agent_route_is_fenced(name, recipient)
            or (
                self._agents.get(name) is not recipient
                and self._onboarding_agents.get(name) is not recipient
            )
        ):
            raise RuntimeError(
                "Cannot install hosted A2A policy for an unpublished recipient"
            )
        self._a2a_policy_generation += 1
        policy = A2AHostedPolicy(
            generation=self._a2a_policy_generation,
            recipient=recipient,
            recipient_id=recipient_id,
            resolver=resolver,
            authorizer=authorizer,
            router=router,
            requester=requester,
        )
        self._a2a_hosted_policies[recipient_id] = policy
        return policy

    async def replace_a2a_hosted_policy(
        self,
        recipient: object,
        *,
        resolver: object,
        authorizer: object,
        router: object,
        requester: object,
    ) -> A2AHostedPolicy:
        """Writer-side API for an authorized live hosted-policy replacement."""
        async with self._a2a_lifecycle_lock:
            return self.install_a2a_hosted_policy(
                recipient,
                resolver=resolver,
                authorizer=authorizer,
                router=router,
                requester=requester,
            )

    def a2a_hosted_policy_for(
        self,
        recipient: object,
    ) -> Optional[A2AHostedPolicy]:
        """Return policy only while this exact recipient remains published."""
        recipient_id = _loaded_agent_did(recipient)
        name = (
            self._agent_names.get(recipient_id)
            if isinstance(recipient_id, str)
            else None
        )
        if (
            not isinstance(recipient_id, str)
            or not isinstance(name, str)
            or self._agent_route_is_fenced(name, recipient)
            or self._agents.get(name) is not recipient
        ):
            return None
        policy = self._a2a_hosted_policies.get(recipient_id)
        if (
            policy is None
            or policy.recipient is not recipient
            or policy.recipient_id != recipient_id
        ):
            return None
        return policy


    def _resolve_hosted_a2a_route_binding(
        self,
        *,
        sender: object,
        requester: object,
        peer: object,
    ) -> tuple[str, object]:
        """Resolve cached peer identities under the caller's lease, without recipient I/O."""

        from kestrel_sovereign.features.peers.directory import (
            PeerAccessDeniedError,
            PeerIdentity,
            PeerNotFoundError,
            PeerProtocolError,
            PeerRequester,
        )

        if not isinstance(requester, PeerRequester) or not isinstance(
            peer, PeerIdentity
        ):
            raise PeerProtocolError("Local A2A route is malformed")
        sender_policy = self.a2a_hosted_policy_for(sender)
        sender_id = _loaded_agent_did(sender)
        if (
            sender_policy is None
            or sender_policy.requester is not requester
            or requester.identity != sender_id
        ):
            raise PeerAccessDeniedError("Local A2A sender is no longer published")

        recipient_name = self._agent_names.get(peer.agent_id)
        recipient = (
            self._agents.get(recipient_name)
            if isinstance(recipient_name, str)
            else None
        )
        recipient_policy = (
            self.a2a_hosted_policy_for(recipient)
            if recipient is not None
            else None
        )
        if (
            recipient is None
            or recipient_policy is None
            or recipient_policy.recipient_id != peer.agent_id
            or recipient_name != peer.routing_key
        ):
            raise PeerNotFoundError("Local A2A recipient is no longer published")

        return sender_id, recipient







    def _revoke_a2a_hosted_policy(self, recipient: object) -> None:
        recipient_id = _loaded_agent_did(recipient)
        if isinstance(recipient_id, str):
            policy = self._a2a_hosted_policies.get(recipient_id)
            if policy is not None and policy.recipient is recipient:
                self._a2a_policy_generation += 1
                self._a2a_hosted_policies.pop(recipient_id, None)
        # Revoke authority before retiring routes. Corrupt app routing must
        # never leave a stale handler's recipient policy usable after removal.
        publication = vars(recipient).get("_native_a2a_publication")
        if publication is not None:
            from kestrel_sovereign.a2a.native_publication import (
                NativeA2APublication,
            )

            if not isinstance(publication, NativeA2APublication):
                raise TypeError("Native publication must be owned by the host")
            publication.withdraw()

    def a2a_sender_identity_witness(
        self,
        signing_did: str,
    ) -> tuple[str, object | None, object | None, str]:
        """Snapshot one sender identity while the caller holds the A2A lease.

        The object references detect replacement even when a new agent reuses
        the same DID and keys; the digest binds the exact verification methods
        consumed by cryptographic verification. ``external`` is a legitimate
        no-local-match state, while ``ambiguous`` always fails closed.
        """
        from kestrel_sovereign.a2a.did_registry import (
            local_a2a_verification_document,
        )
        from kestrel_sovereign.a2a.native_sender import (
            verification_document_fingerprint,
        )

        matches = []
        for agent in self._agents.values():
            document = local_a2a_verification_document(agent, signing_did)
            if document is not None:
                matches.append((agent, getattr(agent, "identity", None), document))
        if not matches:
            return ("external", None, None, "")
        if len(matches) != 1:
            return ("ambiguous", None, None, "")
        agent, identity, document = matches[0]
        return (
            "local",
            agent,
            identity,
            verification_document_fingerprint(document),
        )

    def set_scheduler_polling_managed_by_host(self, managed: bool) -> None:
        """Declare that one host runner exclusively owns scheduler polling."""

        self._scheduler_polling_managed_by_host = bool(managed)

    def scheduler_lifecycle_lock(self, agent_id: str) -> AsyncReaderWriterLock:
        """Return the exclusive lifecycle writer for a scheduler DID."""
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError("scheduler lifecycle lock requires a non-empty DID")
        return self._scheduler_lifecycle_locks.setdefault(
            agent_id, AsyncReaderWriterLock()
        )

    def scheduler_execution_lease(self, agent_id: str):
        """Return a shared execution lease drained by lifecycle writers.

        Scheduled effects hold this lease through their terminal scheduler CAS.
        Removal, rollout authority mutation, and cold initialization retain the
        exclusive lifecycle writer, closing admission before they mutate live
        desired state or routing.
        """

        return self.scheduler_lifecycle_lock(agent_id).read()

    def scheduler_authority_for(
        self, agent_id: str
    ) -> Optional[tuple[str, LocalAgentConfig]]:
        """Return currently desired scheduler authority for ``agent_id``.

        A ``None`` result is a fail-closed authorization denial.  In
        particular, a DID revoked by DELETE remains absent even if the static
        startup config still contains it.
        """
        return self._scheduler_authority_by_did.get(agent_id)

    def is_scheduler_agent_authorized(self, agent_id: str) -> bool:
        """Whether ``agent_id`` remains in the live scheduler desired state."""
        return agent_id in self._scheduler_execution_scope

    def scheduler_authorized_agent_ids(self) -> tuple[str, ...]:
        """Return a snapshot of the live scheduler authorization set."""
        return tuple(self._scheduler_execution_scope)

    def _scheduler_cold_authority_ancestors(
        self,
        agent_id: str,
    ) -> tuple[tuple[str, str, LocalAgentConfig], ...]:
        """Return a cold signed parent chain in root-first load order."""

        current_did = agent_id
        seen = {agent_id}
        ancestors: list[tuple[str, str, LocalAgentConfig]] = []
        while True:
            witness = self._spawn_authority_registry.get(current_did)
            if witness is None or not witness.active:
                break
            parent_did = witness.parent_did
            if parent_did in seen:
                raise RuntimeError("Host spawn authority contains a cycle")
            seen.add(parent_did)
            authority_candidates = (
                *self._agents.values(),
                *self._initializing_agents.values(),
            )
            if any(
                parent_did in _loaded_agent_bound_dids(candidate)
                for candidate in authority_candidates
            ):
                break
            authority = self._scheduler_authority_by_did.get(parent_did)
            if authority is None:
                raise LookupError(
                    "Refusing scheduler cold wake because its signed parent "
                    "is not authorized by live host desired state"
                )
            parent_name, parent_config = authority
            ancestors.append((parent_did, parent_name, parent_config))
            current_did = parent_did
        ancestors.reverse()
        return tuple(ancestors)

    async def _load_scheduler_cold_authority_ancestors(
        self,
        agent_id: str,
        agent_name: str,
    ) -> None:
        """Load every missing scheduler-authorized parent before its child."""

        for (
            parent_did,
            parent_name,
            parent_config,
        ) in self._scheduler_cold_authority_ancestors(agent_id):
            await self._await_admitted_parent_candidate(
                agent_name,
                parent_did,
            )
            if any(
                parent_did in _loaded_agent_bound_dids(candidate)
                for candidate in (
                    *self._agents.values(),
                    *self._initializing_agents.values(),
                )
            ):
                continue
            await self.load_agent(
                parent_name,
                parent_config,
                expected_agent_id=parent_did,
            )

    def _seed_scheduler_authority(
        self, mapping: dict[str, tuple[str, LocalAgentConfig]]
    ) -> None:
        """Replace configured scheduler authority while preserving revocations."""
        active = {
            agent_id: entry
            for agent_id, entry in mapping.items()
            if entry[0] not in self._scheduler_revoked_names
            and agent_id not in self._scheduler_revoked_dids
        }
        self._scheduler_authority_by_did = active
        self._scheduler_authority_by_name = {
            name: agent_id for agent_id, (name, _config) in active.items()
        }
        self._scheduler_execution_scope = set(active)
        for agent_id in active:
            self.scheduler_lifecycle_lock(agent_id)

    def _revoke_scheduler_authority(
        self, name: str, agent_id: Optional[str]
    ) -> Optional[tuple[str, LocalAgentConfig]]:
        """Remove one tenant from live scheduler authority, returning its entry."""
        self._scheduler_revoked_names.add(name)
        if isinstance(agent_id, str) and agent_id:
            self._scheduler_revoked_dids.add(agent_id)
        known_id = agent_id or self._scheduler_authority_by_name.get(name)
        if not isinstance(known_id, str) or not known_id:
            return None
        entry = self._scheduler_authority_by_did.pop(known_id, None)
        self._scheduler_execution_scope.discard(known_id)
        self._scheduler_authority_by_name.pop(name, None)
        return entry

    def _restore_scheduler_authority(
        self, agent_id: Optional[str], entry: Optional[tuple[str, LocalAgentConfig]]
    ) -> None:
        """Restore authority only when an administrative removal did not land."""
        if entry is None or not isinstance(agent_id, str) or not agent_id:
            return
        name, _config = entry
        self._scheduler_revoked_names.discard(name)
        self._scheduler_revoked_dids.discard(agent_id)
        self._scheduler_authority_by_did[agent_id] = entry
        self._scheduler_authority_by_name[name] = agent_id
        self._scheduler_execution_scope.add(agent_id)

    async def revoke_terminal_spawn_scheduler_authority(
        self,
        name: str,
        agent_id: str,
    ) -> None:
        """Drain and revoke one terminal spawned DID from scheduler execution.

        Terminal spawn retirement is identity-scoped.  A later replacement may
        legitimately reuse the display name, so this path records only the old
        DID as revoked and removes a name index only when it still identifies
        that exact DID.
        """

        if not isinstance(name, str) or not name:
            raise ValueError("terminal scheduler revocation requires an agent name")
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError("terminal scheduler revocation requires an agent DID")
        async with self.scheduler_lifecycle_lock(agent_id):
            async with self._lock:
                authority = self._scheduler_authority_by_did.get(agent_id)
                if authority is not None and self._canonical_agent_name(
                    authority[0]
                ) != self._canonical_agent_name(name):
                    raise RuntimeError(
                        "Refusing terminal scheduler revocation with conflicting "
                        "name authority"
                    )
                self._scheduler_revoked_dids.add(agent_id)
                self._scheduler_execution_scope.discard(agent_id)
                self._scheduler_authority_by_did.pop(agent_id, None)
                for indexed_name, indexed_did in tuple(
                    self._scheduler_authority_by_name.items()
                ):
                    if indexed_did == agent_id:
                        self._scheduler_authority_by_name.pop(indexed_name, None)

    async def _begin_dynamic_scheduler_tenant_registration(
        self,
        name: str,
        agent_id: str,
        config: LocalAgentConfig,
        *,
        scheduler_lifecycle_lock_held: bool = False,
    ) -> Optional[_DynamicSchedulerTenantRegistration]:
        """Register a new hosted DID before any feature post-load mutation."""

        if not self._scheduler_polling_managed_by_host:
            return None
        if scheduler_lifecycle_lock_held:
            # Hosted cold execution already owns this DID's non-reentrant
            # lifecycle lease. It is authorized configured state, not a
            # dynamic tenant registration: validate the exact live authority
            # under the manager state lock, then leave ownership untouched.
            async with self._lock:
                existing = self._scheduler_authority_by_did.get(agent_id)
                if existing is None:
                    raise LookupError(
                        "refusing hosted scheduler cold initialization without "
                        "live manager authority"
                    )
                if (
                    existing != (name, config)
                    or self._scheduler_authority_by_name.get(name) != agent_id
                ):
                    raise RuntimeError(
                        "refusing hosted scheduler cold initialization because "
                        "manager authority does not match the claimed tenant"
                    )
            return None
        lifecycle_lock = self.scheduler_lifecycle_lock(agent_id)
        await lifecycle_lock.acquire()
        lock_owned = True
        authority_added = False
        withdrawals = []
        try:
            async with self._lock:
                existing = self._scheduler_authority_by_did.get(agent_id)
                if existing is not None:
                    if existing != (name, config):
                        raise RuntimeError(
                            "scheduler tenant DID is already registered to a "
                            "different hosted configuration"
                        )
                    lifecycle_lock.release()
                    lock_owned = False
                    return None
                if (
                    name in self._scheduler_revoked_names
                    or agent_id in self._scheduler_revoked_dids
                ):
                    raise LookupError(
                        "refusing to reauthorize a scheduler tenant removed "
                        "during this host process"
                    )
                known_id = self._scheduler_authority_by_name.get(name)
                if known_id is not None and known_id != agent_id:
                    raise RuntimeError(
                        "scheduler tenant name is already registered to a "
                        "different hosted DID"
                    )
                hook = self._scheduler_tenant_registration_hook
                if hook is None:
                    raise RuntimeError(
                        "shared PostgreSQL host scheduler is not ready to "
                        "register a runtime-created tenant"
                    )
                self._scheduler_authority_by_did[agent_id] = (name, config)
                self._scheduler_authority_by_name[name] = agent_id
                authority_added = True

            admission, opening = OwnedTaskAdmission(), None
            try:
                registration_task = create_owned_task(
                    hook(name, agent_id, config), retain_originals=True,
                    name=f"scheduler_tenant_registration:{name}", admission=admission,
                )
            except BaseException as error:
                opening, registration_task = error, admission.task
                if registration_task is None:
                    raise
            try:
                cancelled, failure = await await_lifecycle_task_completion(
                    registration_task, withdrawals=withdrawals,
                )
            except BaseException as error:
                cancelled, failure = bool(withdrawals), error
            physical = owned_task_error(registration_task)
            if physical is not None:
                raise execution_observation_error(opening, failure, physical, *withdrawals)
            # Observation failure is not failure of physical registration.
            # Harvest its exact nonce-bearing result before any compensation.
            rollback_protocol = registration_task.result()
            registration = _DynamicSchedulerTenantRegistration(
                self,
                name,
                agent_id,
                config,
                lifecycle_lock,
                rollback_protocol,
            )
            if cancelled or opening is not None or failure is not None:
                compensation = []
                # This exact registration owns the lock until its original
                # rollback settles; refused admission retains that debt.
                lock_owned = False
                await registration._rollback_owner.join(
                    name, withdrawals=withdrawals, finite_errors=compensation,
                )
                terminal = execution_observation_error(opening, failure, *compensation, *withdrawals)
                if terminal is not None:
                    raise terminal
                raise asyncio.CancelledError()
            return registration
        except BaseException:
            if authority_added and lock_owned:
                self._scheduler_execution_scope.discard(agent_id)
                entry = self._scheduler_authority_by_did.get(agent_id)
                if entry == (name, config):
                    self._scheduler_authority_by_did.pop(agent_id, None)
                    if self._scheduler_authority_by_name.get(name) == agent_id:
                        self._scheduler_authority_by_name.pop(name, None)
            if lock_owned:
                lifecycle_lock.release()
            raise

    async def _on_agent_registered(self, name: str, agent: KestrelAgent) -> None:
        """Finish app-owned onboarding before routing publication.

        The historical name is retained for the host integration seam, but
        callers deliberately run this while the candidate is still private.
        Feature routes are live-gated through the manager, so a mounted route
        cannot reach this agent until the later atomic registration commit.
        """
        hook = self._agent_registration_hook
        if hook is not None:
            rollback = await hook(name, agent)
            if rollback is not None and not callable(rollback):
                raise TypeError("agent registration hook rollback must be callable")
            if rollback is not None:
                agent._host_onboarding_rollback = _OwnedLifecycleOperation(rollback)

    async def _complete_registered_agent_readiness(
        self,
        agent: KestrelAgent,
    ) -> bool:
        """Finish deferred hooks after onboarding releases the topology writer.

        A ready hook may start a cognition turn whose tools acquire a shared
        A2A execution lease.  Registration therefore must not run it while
        retaining the exclusive lifecycle writer used for publication and
        app-owned onboarding.  Drive the hook task to settlement so caller
        cancellation cannot strand a successfully published agent forever in
        its deferred-ready state. Return whether the caller was cancelled while
        the manager-owned hook task settled. Once publication has committed,
        that cancellation cannot turn the load into a reported failure: callers
        such as ``create_agent`` still have a persistence handoff to finish.
        """

        gate = self._host_context_publication_gate
        complete_readiness = getattr(
            agent,
            "complete_deferred_agent_readiness",
            None,
        )
        if gate is not None and gate.is_set() and callable(complete_readiness):
            deadline = self._spawn_admission_deadline(agent)
            route_name = next(
                (
                    name
                    for name, candidate in self._agents.items()
                    if candidate is agent
                ),
                None,
            )
            if deadline is not None and route_name is None:
                raise RuntimeError(
                    "Cannot complete signed child readiness without an exact route"
                )

            async def complete_with_authority_deadline() -> None:
                if deadline is None:
                    await complete_readiness()
                    return
                assert route_name is not None
                await self._await_before_spawn_admission_deadline(
                    complete_readiness,
                    deadline=deadline,
                    phase="agent readiness",
                    agent=agent,
                    on_expiry=lambda: self._fence_agent_route(
                        route_name,
                        agent,
                    ),
                )

            task = asyncio.create_task(
                complete_with_authority_deadline(),
                name=(
                    "agent_deferred_readiness:"
                    f"{_loaded_agent_did(agent) or 'unknown'}"
                ),
            )
            cancelled, failure = await await_lifecycle_task_completion(task)
            if failure is not None and is_execution_control_error(failure):
                raise execution_finite_error(failure)
            if isinstance(failure, asyncio.CancelledError):
                # ``on_agent_ready`` is a best-effort post-publication phase.
                # Real agents consume a hook-owned child cancellation inside
                # that phase, but keep this boundary defensive for compatible
                # agent implementations: reporting load cancellation here
                # would leave a routable committed agent while its caller
                # skips persistence handoff.  Caller cancellation is carried
                # separately by ``cancelled`` because the manager-owned task
                # is shielded and driven to settlement.
                logger.warning(
                    "Deferred best-effort readiness cancelled for published "
                    "agent %r; preserving the committed load",
                    _loaded_agent_did(agent),
                )
                return cancelled
            if failure is not None:
                raise failure
            return cancelled
        return False

    async def complete_deferred_agent_readiness(self) -> None:
        """Complete startup readiness behind the registration writer boundary.

        The server opens the host-context gate after publishing host policy.
        A registration may already have inserted an agent into ``_agents`` but
        still be awaiting app-owned onboarding under the A2A lifecycle writer.
        Taking that same writer here makes the startup sweep linearize either
        before publication or after onboarding; it can never run a feature's
        ``on_agent_ready`` hook in the partial interval between them.

        Registrations that publish after this sweep retain the complementary
        post-onboarding call in the registration path.
        """

        async with self._a2a_lifecycle_lock:
            agents = list(self._agents.values())

        seen: set[int] = set()
        for agent in agents:
            if id(agent) in seen:
                continue
            seen.add(id(agent))
            route_name = next(
                (
                    name
                    for name, candidate in self._agents.items()
                    if candidate is agent
                ),
                None,
            )
            try:
                cancelled = await self._complete_registered_agent_readiness(agent)
            except PersistedSpawnMandateExpiredError as exc:
                # A finite child can expire while the server-owned context gate
                # is opening. Its exact route is already fenced by the deadline
                # owner; preserve the host's normal per-agent failure isolation
                # so one terminal child cannot withhold healthy peers.
                failed_name = route_name or _loaded_agent_did(agent) or "unknown"
                logger.error(
                    "Deferred readiness expired for agent %r: %s",
                    failed_name,
                    exc,
                    exc_info=True,
                )
                self._init_failures.append((failed_name, exc))
                continue
            if cancelled:
                raise asyncio.CancelledError()

    async def _initialize_agent(
        self,
        name: str,
        config: LocalAgentConfig,
        *,
        scheduler_lifecycle_lock_held: bool = False,
    ) -> KestrelAgent:
        """Construct and initialize an agent without publishing it to the fleet.

        Keeping initialization separate from registration lets startup initialize
        independent configured agents concurrently, then publish successes in
        deterministic config order. Dynamic ``load_agent`` still uses the same
        path and registration point.

        Args:
            name: Agent name (used as routing key).
            config: LocalAgentConfig with data_dir, port, autostart.

        Returns:
            Initialized KestrelAgent instance.

        Raises:
            ValueError: If agent data directory is invalid.
        """
        if name in self._unpublished_llm_owners:
            raise RuntimeError("unpublished provider cleanup must retire before another birth")
        resolved_dir = config.resolve_data_dir(self._base_data_dir)
        identity_export_dir = (
            config.resolve_identity_export_dir(self._base_data_dir) or resolved_dir
        )

        # Validate the data directory
        errors = config.validate_runtime(base_dir=self._base_data_dir)
        if errors:
            raise ValueError(f"Agent '{name}' validation failed: {'; '.join(errors)}")

        # Get DID from the agent's database
        agent_did = await read_anchor_agent_did(
            str(resolved_dir),
            mode=AgentDIDLookupMode.INITIALIZATION,
        )
        async with self._a2a_lifecycle_lock:
            admission = self._agent_operations.get(
                self._canonical_agent_name(name)
            )
            if admission is not None:
                if not self._operation_is_admitted(admission):
                    raise RuntimeError(
                        "Refusing agent initialization because its manager "
                        "operation is no longer admitted"
                    )
                if (
                    admission.resolved_agent_id is not None
                    and admission.resolved_agent_id != agent_did
                ):
                    raise RuntimeError(
                        "Agent operation resolved conflicting durable identities"
                    )
                admission.resolved_agent_id = agent_did
                if admission.agent_id_resolution_event is not None:
                    admission.agent_id_resolution_event.set()

        # Check database backend
        db_backend = os.environ.get("KESTREL_DB_BACKEND", "sqlite")
        database_url = os.environ.get("KESTREL_DATABASE_URL")

        db_path = str(resolved_dir / "kestrel_prime.db")

        hosted_telegram_resolver = None
        if self._hosted_telegram_route_attestation_resolver_factory is not None:
            hosted_telegram_resolver = (
                self._hosted_telegram_route_attestation_resolver_factory(
                    name, agent_did, config
                )
            )
        hosted_runtime_configured = self._hosted_agent_runtime_factory_configured(
            db_backend,
            database_url,
        )
        lifecycle_policy = None
        if (
            hosted_runtime_configured
            and self._hosted_isolated_runtime_lifecycle_policy_factory is not None
        ):
            lifecycle_policy = (
                self._hosted_isolated_runtime_lifecycle_policy_factory(
                    name, agent_did, config
                )
            )
            if lifecycle_policy is not None and not isinstance(
                lifecycle_policy, HostedIsolatedRuntimeLifecyclePolicy
            ):
                raise TypeError(
                    "hosted isolated runtime lifecycle policy factory returned "
                    "an invalid policy"
                )

        # Build allowed_features set from config (None = load all)
        allowed_features = set(config.features) if config.features is not None else None
        # Materialization is an exact, tenant-local operator approval.  Parse
        # the per-agent multi_agent.toml block before construction so an
        # invalid profile fails this agent's startup rather than silently
        # disabling its approved closure.
        semantic_inference_profile = None
        semantic_inference_limits = None
        semantic_maintenance_limits = None
        semantic_maintenance_allow_prior_verified_snapshot = False
        semantic_capabilities = None
        semantic_inference_configured = config.semantic_inference is not None
        semantic_maintenance_configured = config.semantic_maintenance is not None
        semantic_capabilities_configured = config.semantic_capabilities is not None
        if semantic_inference_configured:
            from kestrel_sovereign.knowledge.inference import (
                inference_limits_from_config,
                inference_profile_from_config,
                validate_inference_profile,
            )

            semantic_inference_profile = inference_profile_from_config(
                config.semantic_inference
            )
            semantic_inference_limits = inference_limits_from_config(
                config.semantic_inference
            )
            if semantic_inference_profile is not None:
                validate_inference_profile(semantic_inference_profile)
        if config.semantic_maintenance is not None:
            from kestrel_sovereign.knowledge.maintenance import (
                maintenance_allows_prior_verified_snapshot,
                maintenance_limits_from_config,
            )

            semantic_maintenance_limits = maintenance_limits_from_config(
                config.semantic_maintenance
            )
            semantic_maintenance_allow_prior_verified_snapshot = (
                maintenance_allows_prior_verified_snapshot(
                    config.semantic_maintenance
                )
            )
        if config.semantic_capabilities is not None:
            from kestrel_sovereign.knowledge.capabilities import (
                semantic_capabilities_from_config,
            )

            semantic_capabilities = semantic_capabilities_from_config(
                config.semantic_capabilities
            )

        agent: Optional[KestrelAgent] = None
        execution_custody = self._execution_custody_for_agent(name, agent_did, config)
        if execution_custody is not None and not hosted_runtime_configured:
            raise ValueError("execution custody requires a PostgreSQL hosted runtime")
        from kestrel_sovereign.execution_custody import bind_execution_custody_snapshot
        llm_service = None
        scheduler_registration: Optional[
            _DynamicSchedulerTenantRegistration
        ] = None
        try:
            # Validate both the original host generation and every ambient
            # admission before provider clients/plugins can be constructed.
            # The service belongs to THIS agent's data root (#2769).
            captured = () if execution_custody is None else (execution_custody,)
            with bind_execution_custody_snapshot(captured):
                llm_service = LLMService(agent_data_dir=resolved_dir)
            scheduler_registration = (
                await self._begin_dynamic_scheduler_tenant_registration(
                    name,
                    agent_did,
                    config,
                    scheduler_lifecycle_lock_held=(
                        scheduler_lifecycle_lock_held
                    ),
                )
            )
            if hosted_runtime_configured:
                runtime_root, runtime_namespace = self._isolated_runtime_scope(
                    agent_did
                )
                shared_postgres_pool = (
                    self._shared_postgres_backend.operational_pool
                    if self._shared_postgres_backend is not None
                    else None
                )
                agent = KestrelAgent(
                    did=agent_did,
                    storage_path=db_path,
                    llm_service=llm_service,
                    database_url=database_url,
                    db_backend="postgres",
                    pg_pool=shared_postgres_pool,
                    execution_custody=execution_custody,
                    shared_postgres_advisory_backend=(
                        self._shared_postgres_backend
                    ),
                    allowed_features=allowed_features,
                    host_context_clause_registry=self._host_context_clause_registry,
                    host_service_resolver=self._host_service_resolver,
                    hosted_telegram_route_attestation_resolver=hosted_telegram_resolver,
                    identity_export_dir=identity_export_dir,
                    constitution_source_descriptor_path=(
                        config.constitution_source_descriptor
                    ),
                    isolated_runtime_root=runtime_root,
                    isolated_runtime_namespace=runtime_namespace,
                    isolated_runtime_legacy_root=resolved_dir / "feature_venvs",
                    isolated_runtime_hosted=True,
                    isolated_runtime_idle_timeout_seconds=(
                        lifecycle_policy.idle_timeout_seconds
                        if lifecycle_policy is not None
                        else None
                    ),
                    isolated_runtime_idle_timeouts=(
                        lifecycle_policy.idle_timeouts
                        if lifecycle_policy is not None
                        else None
                    ),
                    isolated_runtime_telemetry_observer=(
                        lifecycle_policy.telemetry_observer
                        if lifecycle_policy is not None
                        else None
                    ),
                    semantic_inference_profile=semantic_inference_profile,
                    semantic_inference_limits=semantic_inference_limits,
                    semantic_maintenance_limits=semantic_maintenance_limits,
                    semantic_capabilities=semantic_capabilities,
                    semantic_inference_configured=semantic_inference_configured,
                    semantic_maintenance_configured=semantic_maintenance_configured,
                    semantic_capabilities_configured=semantic_capabilities_configured,
                    semantic_maintenance_allow_prior_verified_snapshot=(
                        semantic_maintenance_allow_prior_verified_snapshot
                    ),
                )
            else:
                agent = KestrelAgent(
                    did=agent_did,
                    storage_path=db_path,
                    llm_service=llm_service,
                    allowed_features=allowed_features,
                    host_context_clause_registry=self._host_context_clause_registry,
                    host_service_resolver=self._host_service_resolver,
                    hosted_telegram_route_attestation_resolver=hosted_telegram_resolver,
                    identity_export_dir=identity_export_dir,
                    constitution_source_descriptor_path=(
                        config.constitution_source_descriptor
                    ),
                    semantic_inference_profile=semantic_inference_profile,
                    semantic_inference_limits=semantic_inference_limits,
                    semantic_maintenance_limits=semantic_maintenance_limits,
                    semantic_capabilities=semantic_capabilities,
                    semantic_inference_configured=semantic_inference_configured,
                    semantic_maintenance_configured=semantic_maintenance_configured,
                    semantic_capabilities_configured=semantic_capabilities_configured,
                    semantic_maintenance_allow_prior_verified_snapshot=(
                        semantic_maintenance_allow_prior_verified_snapshot
                    ),
                )

            if self._startup_roster_enabled:
                agent._restart_feature_profile_resolver = (
                    lambda agent_name=name, fallback=allowed_features: (
                        self._current_agent_feature_profile(agent_name, fallback)
                    )
                )

            # Ready hooks may invoke cognition during initialize(), while the
            # candidate is still private. Bind the load-bearing Hold store
            # before that lifecycle begins rather than at routing publication.
            agent._hold_store = self._hold_store
            self._initializing_agents[name] = agent
            if admission is not None and admission.candidate_staged_event is not None:
                admission.candidate_staged_event.set()
            # ``_initializing_agents`` becomes visible before storage has read
            # this candidate's durable spawned_by edge. Concurrent children may
            # wait on this explicit evidence boundary, but must never infer that
            # an as-yet-unread parent is a root.
            agent._agent_manager_authority_evidence_loaded = False
            agent._agent_manager_authority_evidence_event = asyncio.Event()
            # Durable evidence and routable publication are distinct boundaries.
            # A concurrently restoring signed child may verify this candidate as
            # its parent as soon as evidence is loaded, but it cannot project the
            # relation until the parent has committed routing.  Give that child a
            # cancellation-safe boundary to await without polling manager state.
            agent._agent_manager_published = False
            agent._agent_manager_publication_event = asyncio.Event()
            # Publish this before feature initialization. A shared PostgreSQL
            # host must never briefly arm an agent-scoped runner that lacks the
            # manager's live authority and per-DID lifecycle lock.
            agent._scheduler_polling_managed_by_host = (
                self._scheduler_polling_managed_by_host
            )
            agent._host_context_publication_gate = (
                self._host_context_publication_gate
            )
            agent._mcp_oauth_host_policy = self._mcp_oauth_host_policy
            # Keep the live state box attached before initialize: ready hooks
            # can enter cognition while the agent is still absent from
            # ``_agents`` and therefore invisible to manager fan-out.  Leave
            # the observed generation unset until the cognition barrier or
            # registration seam performs a validated bind; construction alone
            # is not proof that the prompt builder already consumes it.
            agent._host_context_publication_state = (
                self._host_context_publication_state
            )
            agent._host_context_publication_generation = None
            # Authority admission owns the ready boundary independently of the
            # server's context-publication gate. A manager used without the
            # server must still keep wake-capable hooks private until the
            # durable spawn relation has been verified and routing published.
            defer_readiness = getattr(
                agent,
                "defer_agent_readiness_to_host",
                None,
            )
            if callable(defer_readiness):
                defer_readiness()
            else:
                # Compatibility for narrow test/legacy candidates that expose
                # the earlier manager-owned readiness seam only.
                agent._host_ready_hooks_deferred = True
            if scheduler_registration is not None:
                agent._dynamic_scheduler_tenant_registration = (
                    scheduler_registration
                )
            stage_callback = _BATCH_STAGE_CALLBACK.get()
            active_boot_semaphore = _BATCH_ACTIVE_BOOT_SEMAPHORE.get()
            active_boot_slot_held = False

            async def verify_host_authority_before_active_boot(
                candidate: KestrelAgent,
            ) -> None:
                nonlocal active_boot_slot_held
                if stage_callback is not None:
                    # Storage has now frozen this candidate's durable mandate.
                    # Release the bounded construction slot while every batch
                    # candidate reaches the same evidence boundary. Receipt
                    # repair also runs outside that active-boot slot: a child
                    # can wait for its parent's repaired evidence, so holding a
                    # concurrency-one slot here would deadlock the parent.
                    # Child-first config order therefore cannot hide a staged
                    # parent's own mandate at concurrency=1.
                    if (
                        active_boot_semaphore is not None
                        and active_boot_slot_held
                    ):
                        active_boot_semaphore.release()
                        active_boot_slot_held = False
                    await stage_callback(name, candidate)
                admission = self._agent_operations.get(
                    self._canonical_agent_name(name)
                )
                if admission is not None:
                    # Identity/provider setup may have yielded since the first
                    # live-spawn check. Re-prove the captured parent receipt at
                    # the final boundary before feature workers can start.
                    await self._verify_live_spawn_parent_before_child_start(
                        admission
                    )
                await self._recover_interrupted_spawn_receipt(name, candidate)
                # An active host witness and an unsigned local edge are a
                # recoverable crash window, not verified parent authority.
                # Publish evidence only after repair has durably restored the
                # signed receipt so a concurrently staged descendant cannot
                # recursively reject this parent based on the stale edge.
                candidate._agent_manager_authority_evidence_loaded = True
                candidate._agent_manager_authority_evidence_event.set()
                if stage_callback is not None and active_boot_semaphore is not None:
                    await active_boot_semaphore.acquire()
                    active_boot_slot_held = True
                await self._await_initializing_parent_evidence(
                    name,
                    candidate,
                )
                async with self._a2a_lifecycle_lock:
                    admission = self._agent_operations.get(
                        self._canonical_agent_name(name)
                    )
                    if admission is None or not self._operation_is_admitted(admission):
                        raise RuntimeError(
                            "Refusing active agent initialization because the "
                            "manager operation is no longer admitted"
                        )
                    async with self._lock:
                        self._verify_agent_authority(name, candidate)
                        self._remember_persistent_spawn_config(
                            name,
                            agent_did,
                            config,
                        )

            agent._host_authority_preflight = (
                verify_host_authority_before_active_boot
            )
            agent._host_authority_expiry_callback = (
                lambda candidate, *, raising_task: (
                    self._expire_host_authority_candidate(
                        name, candidate, raising_task=raising_task
                    )
                )
            )
            if active_boot_semaphore is not None:
                await active_boot_semaphore.acquire()
                active_boot_slot_held = True
            try:
                pre_initialize = self._agent_pre_initialize_hook
                if pre_initialize is not None:
                    pre_initialize(name, agent)
                await agent.initialize()
            finally:
                if active_boot_semaphore is not None and active_boot_slot_held:
                    active_boot_semaphore.release()
                    active_boot_slot_held = False
        except BaseException as initialization_failure:
            from kestrel_sovereign.execution_custody import (
                execution_finite_error,
                is_execution_control_error,
            )
            if agent is not None:
                # The constructed candidate owns the initialization receipt as
                # well as its native resources. Rollback cannot replace that
                # receipt with a weaker cancellation/cleanup failure.
                if is_execution_control_error(initialization_failure):
                    agent._remember_shutdown_control(initialization_failure)
                try:
                    await self._discard_unpublished_initialized_agents([(name, agent)])
                except BaseException as cleanup_failure:
                    terminal = execution_finite_error(
                        initialization_failure, cleanup_failure, retain_originals=True,
                        isolate_control_originals=True,
                    )
                    if terminal is not None and is_execution_control_error(terminal):
                        raise terminal
                    raise
                if isinstance(
                    initialization_failure,
                    PersistedSpawnMandateExpiredError,
                ):
                    agent_id = _loaded_agent_did(agent)
                    if not isinstance(agent_id, str) or not agent_id:
                        raise RuntimeError(
                            "Expired spawned candidate has no stable identity"
                        ) from initialization_failure
                    self.record_expired_spawn_retirement(
                        name,
                        expected_child_did=agent_id,
                        data_dir=config.resolve_data_dir(self._base_data_dir),
                    )
            else:
                from kestrel_sovereign.execution_custody import (
                    retire_process_runtime_custody,
                )
                retire_process_runtime_custody(execution_custody)
                cleanup_failure = None
                if scheduler_registration is not None:
                    _, rollback_failure = await scheduler_registration._rollback_owner.join(name)
                    if rollback_failure is not None:
                        cleanup_failure = rollback_failure
                        logger.error(
                            "Failed to roll back scheduler registration for %r",
                            name,
                            exc_info=(
                                type(rollback_failure),
                                rollback_failure,
                                rollback_failure.__traceback__,
                            ),
                        )
                if llm_service is not None:
                    try:
                        await retire_unpublished_llm(
                            self._unpublished_llm_owners, name, llm_service, captured,
                        )
                    except BaseException as error:
                        from kestrel_sovereign.execution_custody import (
                            execution_finite_error,
                        )
                        cleanup_failure = execution_finite_error(
                            cleanup_failure, error, retain_originals=True,
                            isolate_control_originals=True,
                        )
                        logger.warning(
                            "Failed to close LLM service for uninitialized agent %r",
                            name,
                            exc_info=True,
                        )
                if cleanup_failure is not None:
                    from kestrel_sovereign.execution_custody import (
                        execution_finite_error,
                        is_execution_control_error,
                    )
                    terminal = execution_finite_error(
                        initialization_failure, cleanup_failure, retain_originals=True,
                        isolate_control_originals=True,
                    )
                    if terminal is not None and is_execution_control_error(terminal):
                        raise terminal
            raise
        # Spawn-mandate enforcement (restricted_tools hook + spawn_mandate attach)
        # is reattached inside KestrelAgent.initialize() from the persisted
        # delegation edge (#2137), so it covers every boot path — not just this
        # one — uniformly.

        assert agent is not None
        return agent

    @staticmethod
    def _commit_dynamic_scheduler_registration(agent: KestrelAgent) -> None:
        """Commit a pending dynamic scheduler tenant after host onboarding."""

        registration = getattr(
            agent, "_dynamic_scheduler_tenant_registration", None
        )
        if not isinstance(registration, _DynamicSchedulerTenantRegistration):
            return
        registration.commit()
        delattr(agent, "_dynamic_scheduler_tenant_registration")

    @staticmethod
    def _commit_host_onboarding(agent: KestrelAgent) -> None:
        """Retire rollback custody after routing publication commits."""

        rollback = vars(agent).get("_host_onboarding_rollback")
        if isinstance(rollback, _OwnedLifecycleOperation) and rollback.attempted:
            pending = RuntimeError("cannot commit host onboarding after rollback began")
            pending._kestrel_native_retirement_debts = ((rollback, rollback.admission.task),)
            raise execution_finite_error(
                rollback.failure, pending, retain_originals=True,
                isolate_control_originals=True,
            )
        vars(agent).pop("_host_onboarding_rollback", None)

    @staticmethod
    async def _rollback_host_onboarding(
        name: str,
        agent: KestrelAgent,
        *, withdrawals: list[BaseException] | None = None,
        finite_errors: list[BaseException] | None = None,
    ) -> tuple[bool, Optional[BaseException]]:
        """Join app-state rollback while the registration writer is held."""

        onboarding_rollback = vars(agent).get(
            "_host_onboarding_rollback",
            None,
        )
        if onboarding_rollback is None:
            return False, None
        if not isinstance(onboarding_rollback, _OwnedLifecycleOperation):
            onboarding_rollback = _OwnedLifecycleOperation(onboarding_rollback)
            agent._host_onboarding_rollback = onboarding_rollback
        result = await onboarding_rollback.join(name, withdrawals=withdrawals, finite_errors=finite_errors)
        if onboarding_rollback.failure is None:
            vars(agent).pop("_host_onboarding_rollback", None)
        return result

    @staticmethod
    async def _shutdown_unregistered_agent(
        name: str, agent: KestrelAgent
    ) -> None:
        """Release a fully or partially initialized agent never published.

        Concurrent fleet startup can be cancelled after one initializer has
        completed but before deterministic registration begins. Such agents
        are invisible to ``shutdown_all()``, so the startup path owns their
        cleanup explicitly.
        """
        cancelled = False
        finite_errors, withdrawals = [], []
        rollback_cancelled, onboarding_failure = (
            await AgentManager._rollback_host_onboarding(name, agent, withdrawals=withdrawals, finite_errors=finite_errors)
        )
        cancelled = cancelled or rollback_cancelled
        rollback_failure: Optional[BaseException] = None
        registration = getattr(
            agent, "_dynamic_scheduler_tenant_registration", None
        )
        if isinstance(registration, _DynamicSchedulerTenantRegistration):
            # Stop future selection before feature shutdown can yield. The
            # owned rollback task keeps the global protocol cleanup joinable
            # across repeated caller cancellation.
            rollback_cancelled, rollback_failure = (
                await registration._rollback_owner.join(name, withdrawals=withdrawals, finite_errors=finite_errors)
            )
            cancelled = cancelled or rollback_cancelled
            if registration._rollback_owner.failure is None:
                delattr(agent, "_dynamic_scheduler_tenant_registration")
        shutdown_failure: Optional[BaseException] = None
        try:
            await asyncio.wait_for(agent.shutdown(), timeout=SHUTDOWN_TIMEOUT)
        except asyncio.CancelledError as error:
            cancelled = True
            shutdown_failure = error
            logger.warning(
                "Unregistered agent %r shutdown was cancelled; "
                "joining durable cleanup before propagating cancellation",
                name,
            )
        except asyncio.TimeoutError as exc:
            logger.warning(
                "Failed to clean up unregistered agent %r: %s",
                name,
                exc,
                exc_info=True,
            )
        except BaseException as error:
            shutdown_failure = error
        # A bounded KestrelAgent shutdown can hand durable dispatcher release
        # plus storage close to its own shielded continuation.  This startup
        # cleanup path is still its lifecycle owner, so join that continuation
        # rather than dropping the only reference while its SQLite backend is
        # live. Lightweight test doubles do not expose this contract.
        try:
            cancelled = await await_agent_shutdown_completion(
                agent, prior_error=shutdown_failure, withdrawals=withdrawals, finite_errors=finite_errors,
            ) or cancelled
        except BaseException as error:
            shutdown_failure = error
        failures = [
            failure
            for failure in (onboarding_failure, rollback_failure, shutdown_failure)
            if failure is not None
        ]
        failures.extend(finite_errors)
        failures.extend(withdrawals)
        if failures:
            _raise_lifecycle_outcomes(
                "Unregistered agent integration rollback failed",
                failures,
            )
        if cancelled:
            raise asyncio.CancelledError()

    def _withdraw_initialized_agent(self, name: str, agent: KestrelAgent) -> None:
        """Synchronously withdraw one initialized result from published state.

        Callers that are withdrawing a result which was ever published must
        hold ``_a2a_lifecycle_lock``.  The no-publication cleanup path owns the
        result privately, so it can use the same one source of truth without a
        lifecycle lease.  Shutdown intentionally remains outside this method:
        it can run arbitrary slow cleanup only after topology is no longer
        observable.
        """

        self._fence_agent_route(name, agent)

        # Wake any concurrently initializing descendants before withdrawing
        # this private candidate.  The false marker makes the wake a failure,
        # never evidence that the parent was verified.
        authority_evidence_event = vars(agent).get(
            "_agent_manager_authority_evidence_event"
        )
        if isinstance(authority_evidence_event, asyncio.Event):
            authority_evidence_event.set()
        agent._agent_manager_published = False
        publication_event = vars(agent).get("_agent_manager_publication_event")
        if isinstance(publication_event, asyncio.Event):
            # Wake descendants on failure too.  The false publication marker
            # below makes the wake a refusal, never counterfeit authority.
            publication_event.set()
        mcp = vars(agent).get("_native_mcp_publication")
        failures = []
        if mcp is not None:
            from kestrel_sovereign.mcp_server.publication import NativeMCPPublication

            if not isinstance(mcp, NativeMCPPublication) or mcp.agent is not agent:
                failures.append(TypeError("Native MCP retirement requires its original host publication"))
            else:
                try:
                    mcp.withdraw()
                except BaseException as error:  # noqa: BLE001 - revoke both protocols before preserving original failures
                    failures.append(error)
        try:
            self._revoke_a2a_hosted_policy(agent)
        except BaseException as error:  # noqa: BLE001 - retain original A2A and MCP retirement failures together
            failures.append(error)
        if failures:
            raise execution_finite_error(*failures, retain_originals=True)
        if self._onboarding_agents.get(name) is agent:
            self._onboarding_agents.pop(name, None)
        if self._initializing_agents.get(name) is agent:
            self._initializing_agents.pop(name, None)
        if self._agents.get(name) is agent:
            self._agents.pop(name, None)
        agent_id = _loaded_agent_did(agent)
        if agent_id is not None and self._agent_names.get(agent_id) == name:
            self._agent_names.pop(agent_id, None)
        if (
            agent_id is not None
            and self._prepared_agent_names.get(agent_id) == (name, agent)
        ):
            self._prepared_agent_names.pop(agent_id, None)
        self._withdraw_restored_spawn_authority(name, agent_id)
        withdrawn_bound_dids = _loaded_agent_bound_dids(agent)
        surviving_candidates: list[KestrelAgent] = []
        for candidate in (
            *self._agents.values(),
            *self._onboarding_agents.values(),
            *self._initializing_agents.values(),
            *(prepared[1] for prepared in self._prepared_agent_names.values()),
            *(
                admission.child
                for admission in self._agent_operations.values()
                if admission.child is not None
            ),
        ):
            if candidate is agent or any(
                candidate is existing for existing in surviving_candidates
            ):
                continue
            surviving_candidates.append(candidate)

        def retains_unsigned_lineage(candidate: KestrelAgent, bound_did: str) -> bool:
            mandate = vars(candidate).get("_persisted_spawn_mandate")
            return (
                bound_did in _loaded_agent_bound_dids(candidate)
                and isinstance(mandate, SpawnMandate)
                and not mandate.parent_signature
            )

        for bound_did in withdrawn_bound_dids:
            guarded_by_survivor = any(
                retains_unsigned_lineage(candidate, bound_did)
                for candidate in surviving_candidates
            )
            if guarded_by_survivor:
                self._non_governing_spawn_lineage.add(bound_did)
            else:
                self._non_governing_spawn_lineage.discard(bound_did)
        self._release_preflight_spawn_reservation(name, agent, agent_id)
        if vars(agent).get("_agent_manager_authority_prepared") is self:
            agent._agent_manager_authority_prepared = None
        if vars(agent).get("_agent_manager") is self:
            agent._agent_manager = None
        self._clear_withdrawn_agent_route_fence(name, agent)
        disarm_host_authority_deadline(agent)

    async def _discard_unpublished_initialized_agent(
        self, name: str, agent: KestrelAgent
    ) -> None:
        """Withdraw and clean up one initialized agent that never committed.

        A dynamic scheduler registration deliberately remains private until
        host onboarding commits.  This method is therefore the one cleanup
        owner for every initialized result that cannot be published, whether
        publication was rejected, onboarding failed, or cancellation arrived
        while waiting for the A2A lifecycle writer.
        """

        expiry_cleanup = vars(agent).get(
            "_host_authority_expiry_cleanup_task"
        )
        if (
            isinstance(expiry_cleanup, asyncio.Task)
            and expiry_cleanup is not asyncio.current_task()
        ):
            _cancelled, failure = await await_lifecycle_task_completion(
                expiry_cleanup
            )
            if failure is not None:
                raise failure
            return

        # Prepared restored authority is a real cap/topology reservation even
        # before routing publication. Withdraw it under the same lock order as
        # preparation so a concurrent spawn or restore cannot admit against a
        # half-rolled-back projection. An initializer cancelled while waiting
        # for that boundary remains privately owned and must not reacquire the
        # writer that prevented it from preparing in the first place.
        if vars(agent).get("_agent_manager_authority_prepared") is self:
            async with self._a2a_lifecycle_lock:
                async with self._lock:
                    self._withdraw_initialized_agent(name, agent)
        else:
            self._withdraw_initialized_agent(name, agent)
        await self._shutdown_retained_unregistered_agent(name, agent)

    async def _shutdown_retained_unregistered_agent(
        self, name: str, agent: KestrelAgent
    ) -> None:
        """Shut down a never-published agent, retaining its storage handle.

        The handle is retained before the shutdown starts, so nothing a
        caller releases afterwards (a rolled-back spawn's refund or runtime
        removal, or the same name admitted again) runs while the worker its
        storage close left running may still hold the databases (#4328).
        """
        self._retain_agent_storage(name, agent)
        try:
            await self._shutdown_unregistered_agent(name, agent)
        finally:
            self._releases().release_agent_resources(name)

    async def _discard_unpublished_initialized_agents(
        self,
        agents: list[tuple[str, KestrelAgent]],
        *,
        already_withdrawn: bool = False,
    ) -> bool:
        """Finish cleanup for every unpublished initialization despite cancel.

        A batch load can have several fully initialized agents waiting behind
        the A2A lifecycle writer.  Run each cleanup in its own owned task and
        join every one through the lifecycle helper, so cancelling the batch
        cannot strand either an invisible agent or its pending scheduler
        registration.  Returns whether the caller observed cancellation after
        all cleanup reached a terminal result.
        """

        cleanup = (
            self._shutdown_retained_unregistered_agent
            if already_withdrawn
            else self._discard_unpublished_initialized_agent
        )
        cleanup_owners = []
        for name, agent in agents:
            owner = vars(agent).get("_unpublished_cleanup_owner")
            if owner is None:
                owner = _OwnedLifecycleOperation(
                    lambda name=name, agent=agent: cleanup(name, agent),
                    phase="agent_unpublished_cleanup", resource=agent,
                )
                agent._unpublished_cleanup_owner = owner
            admission = self._agent_operations.get(self._canonical_agent_name(name))
            if admission is not None:
                # The admitted name remains the private root after routing
                # withdrawal, including a refused/failed original cleanup.
                admission.child = agent
            cleanup_owners.append((name, owner))
            owner.start(name)
        cancelled = False
        withdrawals = []
        failures: list[Exception] = []
        fatal: Optional[BaseException] = None
        control = None
        for name, owner in cleanup_owners:
            try:
                cleanup_cancelled, cleanup_failure = (
                    await owner.join(name)
                )
            except BaseException as error:
                cleanup_cancelled, cleanup_failure = False, error
            cancelled = cancelled or cleanup_cancelled
            if cleanup_failure is not None:
                withdrawals.extend(error for error in _explicit_control_chain(cleanup_failure)
                                   if isinstance(error, asyncio.CancelledError)
                                   and all(error is not prior for prior in withdrawals))
            control = execution_finite_error(
                control, cleanup_failure, retain_originals=True,
                isolate_control_originals=True,
            )
            if cleanup_failure is None:
                continue
            if isinstance(cleanup_failure, asyncio.CancelledError):
                cancelled = True
            elif isinstance(cleanup_failure, Exception):
                failures.append(cleanup_failure)
            elif fatal is None:
                fatal = cleanup_failure
        # Every independent owner is terminal. Native control evidence must
        # survive even a concurrent caller cancellation; ordinary cleanup
        # failures retain the historical cancellation precedence below.
        if control is not None and is_execution_control_error(control):
            raise control
        if cancelled:
            if withdrawals:
                raise execution_finite_error(
                    *withdrawals, control, retain_originals=True,
                    prefer_cancellation=True, isolate_control_originals=True,
                )
            raise asyncio.CancelledError()
        if fatal is not None:
            raise fatal
        if failures:
            raise ExceptionGroup(
                "One or more unpublished initialized agents failed to clean up",
                failures,
            )
        return False

    def _restore_persisted_spawn_authority(
        self,
        name: str,
        agent: KestrelAgent,
        agent_id: str,
        *,
        project: bool = True,
        allow_initializing_parent: bool = False,
    ) -> None:
        """Project one durable ``spawned_by`` edge into runtime indexes.

        The maps are caches used by the existing control paths, not an
        authority source.  A fresh spawn projects its final signed mandate as
        restrictive provisional authority before publication; ``_do_spawn``
        later converts its reserved cap slot at the budget + governance commit.
        """

        # Read concrete instance state rather than ``getattr`` so permissive
        # test/proxy objects cannot synthesize an apparent authority value.
        mandate = vars(agent).get("_persisted_spawn_mandate")
        if mandate is None:
            return
        if not isinstance(mandate, SpawnMandate):
            raise TypeError("persisted spawn authority must be a SpawnMandate")

        admission = self._agent_operations.get(self._canonical_agent_name(name))
        live_spawn_admission = (
            admission is not None
            and admission.kind in {"spawn", "direct-spawn-test"}
            and not admission.committed
        )

        # Legacy spawned_by edges are unsigned attribution. They continue to
        # re-apply restrictions on the child, but can never recreate parental
        # governance. A signed receipt is restored only when its parent is
        # loaded and the signature verifies against that parent's live,
        # trusted identity.
        if not mandate.parent_signature:
            self._refuse_unrestored_delegated_budget(name, agent)
            if project:
                self._non_governing_spawn_lineage.update(
                    _loaded_agent_bound_dids(agent)
                )
            return
        if not mandate.authority_committed and not live_spawn_admission:
            raise RuntimeError(
                "Refusing to restore a spawn receipt that never completed governance"
            )
        parent_items = list(self._agents.items())
        if (
            live_spawn_admission
            and admission is not None
            and admission.spawn_parent is not None
            and not any(
                published is admission.spawn_parent
                for _name, published in parent_items
            )
        ):
            # The public spawn admission owns the exact parent object even for
            # compatibility callers that did not first publish that root in
            # this manager.  Never generalize this to cold restoration.
            parent_items.append(
                ("<admitted-spawn-parent>", admission.spawn_parent)
            )
        if allow_initializing_parent:
            for candidate_name, candidate in self._initializing_agents.items():
                if not any(
                    published is candidate for _name, published in parent_items
                ):
                    parent_items.append((candidate_name, candidate))
        parent_matches = [
            (candidate_name, candidate)
            for candidate_name, candidate in parent_items
            if mandate.parent_did in _loaded_agent_bound_dids(candidate)
        ]
        if len(parent_matches) > 1:
            raise RuntimeError(
                "Persisted spawn mandate parent identity is ambiguous"
            )
        if not parent_matches:
            raise PersistedSpawnParentUnavailableError(
                "Refusing to publish a signed child before its parent authority "
                "is loaded"
            )
        _parent_name, parent = parent_matches[0]
        parent_lineage = vars(parent).get("_persisted_spawn_mandate")
        if (
            any(
                parent_did in self._non_governing_spawn_lineage
                for parent_did in _loaded_agent_bound_dids(parent)
            )
            or (
                isinstance(parent_lineage, SpawnMandate)
                and not parent_lineage.parent_signature
            )
        ):
            raise RuntimeError(
                "Refusing to restore signed authority through a non-governing parent"
            )
        self._validate_loaded_spawn_authority_chain(_parent_name, parent)
        authority_parent_did = _loaded_agent_did(parent)
        if authority_parent_did is None:
            raise PersistedSpawnParentUnavailableError(
                "Refusing to publish a signed child without stable parent authority"
            )
        parent_state = vars(parent)
        parent_identity = parent_state.get("identity")
        parent_private_key = parent_state.get("_private_key")
        public_key = None
        public_key_getter = getattr(parent_private_key, "public_key", None)
        if callable(public_key_getter):
            public_key = public_key_getter()
        if public_key is None and parent_identity is not None:
            legacy_keypair = getattr(parent_identity, "legacy_keypair", None)
            public_key = getattr(legacy_keypair, "public_key", None)
        from kestrel_sovereign.spawn.mandate import verify_mandate

        if not verify_mandate(
            mandate,
            public_key,
            parent_identity=parent_identity,
        ):
            raise RuntimeError("Persisted spawn mandate signature is invalid")

        if (
            mandate.ttl_seconds > 0
            and remaining_spawn_ttl_seconds(
                mandate.created_at,
                mandate.ttl_seconds,
            ) <= 0
        ):
            raise PersistedSpawnMandateExpiredError(
                "Persisted spawn mandate has expired"
            )

        if mandate.child_did != agent_id:
            raise RuntimeError(
                "Persisted spawn mandate child DID does not match the loaded agent"
            )
        parent_did = authority_parent_did
        if not isinstance(parent_did, str) or not parent_did or parent_did == agent_id:
            raise RuntimeError("Persisted spawn mandate has an invalid parent DID")
        self._validate_restored_mandate_ceiling(parent, mandate)

        canonical_name = self._canonical_agent_name(name)
        persistent_registration = (
            self._persistent_spawn_registrations.get(canonical_name)
            if mandate.ttl_seconds <= 0
            else None
        )
        if (
            persistent_registration is not None
            and persistent_registration[1] != agent_id
        ):
            raise RuntimeError(
                f"Agent {name!r} conflicts with a different persistent spawn "
                "registration"
            )
        for recorded_parent, children in self._parent_children.items():
            if recorded_parent == parent_did:
                continue
            if any(
                self._canonical_agent_name(child) == canonical_name
                for child in children
            ):
                raise RuntimeError(
                    f"Agent {name!r} is already attached to a different parent"
                )

        existing = self._child_mandates.get(name)
        if existing is not None:
            existing_parent_did = existing.parent_did
            existing_parent_matches = [
                candidate
                for candidate in self._agents.values()
                if existing_parent_did in _loaded_agent_bound_dids(candidate)
            ]
            if len(existing_parent_matches) == 1:
                existing_parent_did = (
                    _loaded_agent_did(existing_parent_matches[0])
                    or existing_parent_did
                )
            if (
                existing_parent_did != parent_did
                or existing.child_did != agent_id
            ):
                raise RuntimeError(
                    f"Agent {name!r} has conflicting persisted spawn authority"
                )

        # Treat the durable child->parent edges as a directed forest.  Walk
        # DIDs rather than routing names so load order and renames cannot hide
        # a cycle (A spawned_by B, B spawned_by A).  Any already-corrupt loop
        # is also refused instead of being extended into recursive control
        # paths such as terminate_child and delegation-chain construction.
        authority_candidates = list(self._agents.values())
        for candidate in self._initializing_agents.values():
            if not any(candidate is existing for existing in authority_candidates):
                authority_candidates.append(candidate)

        def canonical_authority_did(claimed_did: str) -> str:
            matches = [
                candidate
                for candidate in authority_candidates
                if claimed_did in _loaded_agent_bound_dids(candidate)
            ]
            if len(matches) > 1:
                raise RuntimeError(
                    "Persisted spawn mandate parent identity is ambiguous"
                )
            if len(matches) == 1:
                return _loaded_agent_did(matches[0]) or claimed_did
            return claimed_did

        authority_edges = list(self._child_mandates.values())
        for candidate in self._initializing_agents.values():
            staged = vars(candidate).get("_persisted_spawn_mandate")
            if not isinstance(staged, SpawnMandate) or not staged.parent_signature:
                continue
            if staged.child_did not in _loaded_agent_bound_dids(candidate):
                raise RuntimeError(
                    "Persisted spawn mandate child DID does not match its "
                    "initializing agent"
                )
            if not any(
                edge.child_did == staged.child_did
                and edge.parent_did == staged.parent_did
                for edge in authority_edges
            ):
                authority_edges.append(staged)

        parent_by_child: dict[str, str] = {}
        for recorded in authority_edges:
            recorded_child = recorded.child_did
            recorded_parent = canonical_authority_did(recorded.parent_did)
            recorded_child = canonical_authority_did(recorded_child)
            if not isinstance(recorded_child, str) or not recorded_child:
                continue
            prior_parent = parent_by_child.get(recorded_child)
            if prior_parent is not None and prior_parent != recorded_parent:
                raise RuntimeError(
                    "Persisted spawn authority has conflicting parents for one DID"
                )
            parent_by_child[recorded_child] = recorded_parent
        ancestor = parent_did
        visited: set[str] = set()
        while ancestor in parent_by_child:
            if ancestor == agent_id or ancestor in visited:
                raise RuntimeError("Persisted spawn authority contains a cycle")
            visited.add(ancestor)
            ancestor = parent_by_child[ancestor]
        if ancestor == agent_id:
            raise RuntimeError("Persisted spawn authority contains a cycle")

        # A signed child cannot restore more delegation depth than its parent
        # still owns.  This is the restart equivalent of _run_admitted_spawn's
        # live depth reduction, except a persisted signed receipt is immutable:
        # reject an oversized edge rather than rewriting its signed fields.
        parent_mandate = next(
            (
                recorded
                for child_name, recorded in self._child_mandates.items()
                if self._canonical_agent_name(child_name)
                == self._canonical_agent_name(_parent_name)
            ),
            None,
        )
        if parent_mandate is None:
            staged_parent_mandate = vars(parent).get("_persisted_spawn_mandate")
            if (
                isinstance(staged_parent_mandate, SpawnMandate)
                and staged_parent_mandate.parent_signature
            ):
                parent_mandate = staged_parent_mandate
        if parent_mandate is not None:
            if parent_mandate.child_did not in _loaded_agent_bound_dids(parent):
                raise RuntimeError(
                    "Persisted parent mandate does not match its loaded identity"
                )
            parent_depth = getattr(parent_mandate, "max_child_depth", 0)
            allowed_depth = parent_depth - 1
            if parent_depth <= 0 or mandate.max_child_depth > allowed_depth:
                raise RuntimeError(
                    "Persisted spawn mandate exceeds the parent's remaining "
                    "child-depth authority"
                )

        reservation = self._preflight_spawn_reservations.get(canonical_name)
        owns_reservation = (
            reservation is not None
            and reservation[0] is agent
            and reservation[1] == agent_id
        )
        durable_witness = self._spawn_authority_registry.get(agent_id)
        # A cold receipt arbitrates ahead of live spawn admissions: those
        # admissions remain rollback owners until governance commit.  Count
        # every durable/cold/retained slot, but neither this receipt's own
        # preflight reservation nor a still-active live admission that must
        # yield if the cold receipt consumes the final slot.
        live_admission_slots = sum(
            1
            for candidate in self._agent_operations.values()
            if candidate.spawn_slot_active
        )
        cold_restore_slots = max(
            0,
            self._spawn_cap_slots_in_use()
            - int(owns_reservation)
            - live_admission_slots,
        )
        if (
            existing is None
            and not live_spawn_admission
            and durable_witness is None
            and persistent_registration is None
            and cold_restore_slots >= self._max_spawned_agents
        ):
            raise RuntimeError(
                "Persisted spawn authority exceeds the configured spawned-agent cap"
            )
        # Signature, identity, ancestry, and TTL are verified above. Only now
        # may unsupported cold delegated-wallet custody refuse publication;
        # doing this first would mask an expired receipt and prevent its host
        # witness from advancing to terminal retirement.
        self._refuse_unrestored_delegated_budget(name, agent)
        if mandate.ttl_seconds <= 0 and not live_spawn_admission:
            self._persistent_spawn_registrations[canonical_name] = (
                name,
                agent_id,
            )
            self._persistent_spawn_parent_dids[canonical_name] = (
                agent_id,
                parent_did,
            )
            self._persistent_spawn_mandates[canonical_name] = mandate
        if not project:
            return

        self._non_governing_spawn_lineage.difference_update(
            _loaded_agent_bound_dids(agent)
        )
        children = self._parent_children.setdefault(parent_did, [])
        if not any(
            self._canonical_agent_name(child) == canonical_name for child in children
        ):
            children.append(name)
        self._child_mandates[name] = mandate
        if live_spawn_admission:
            # This is enforcement, not yet a governance/cap commit.  The
            # admission remains the rollback owner and live-spawn TTL
            # registration still occurs only after ``spawn_agent`` succeeds.
            admission.provisional_spawn_authority = True
        else:
            self._ensure_spawn_lifecycle().restore_persisted_child(
                name,
                mandate,
                authority_parent_did=parent_did,
                arm_ttl=False,
            )
        if owns_reservation and not live_spawn_admission:
            self._preflight_spawn_reservations.pop(canonical_name, None)
            if vars(agent).get("_agent_manager_authority_reserved") is self:
                agent._agent_manager_authority_reserved = None

    def _validate_loaded_spawn_authority_chain(
        self,
        child_name: str,
        child_agent: KestrelAgent,
    ) -> None:
        """Require every spawned ancestor to retain live signed authority.

        A loaded process is not itself a mandate.  TTL cleanup can be delayed
        or fail closed while the process remains addressable, so descendant
        restoration must walk the durable relation chain and re-prove each
        receipt at the moment it grants authority to another generation.
        """

        from kestrel_sovereign.spawn.mandate import verify_mandate

        current_name = child_name
        current_agent: object = child_agent
        visited: set[str] = set()
        while True:
            receipt = vars(current_agent).get("_persisted_spawn_mandate")
            if receipt is None:
                return
            if not isinstance(receipt, SpawnMandate):
                raise TypeError("persisted spawn authority must be a SpawnMandate")
            current_did = _loaded_agent_did(current_agent)
            if current_did is None or current_did in visited:
                raise RuntimeError("Persisted spawn authority chain is invalid")
            visited.add(current_did)
            if self._child_mandates.get(current_name) is not receipt:
                raise PersistedSpawnParentUnavailableError(
                    "Refusing descendant authority through a parent whose "
                    "spawn relation is no longer active"
                )
            if not receipt.parent_signature or not receipt.authority_committed:
                raise RuntimeError(
                    "Persisted spawn authority chain contains an inactive receipt"
                )
            if receipt.child_did != current_did:
                raise RuntimeError(
                    "Persisted spawn authority chain has a mismatched child DID"
                )
            if (
                receipt.ttl_seconds > 0
                and remaining_spawn_ttl_seconds(
                    receipt.created_at,
                    receipt.ttl_seconds,
                ) <= 0
            ):
                raise RuntimeError("Persisted parent spawn mandate has expired")

            ancestor_matches = [
                (candidate_name, candidate)
                for candidate_name, candidate in self._agents.items()
                if receipt.parent_did in _loaded_agent_bound_dids(candidate)
            ]
            if len(ancestor_matches) != 1:
                raise PersistedSpawnParentUnavailableError(
                    "Refusing descendant authority without one loaded parent chain"
                )
            ancestor_name, ancestor = ancestor_matches[0]
            ancestor_state = vars(ancestor)
            ancestor_identity = ancestor_state.get("identity")
            ancestor_private_key = ancestor_state.get("_private_key")
            public_key = None
            public_key_getter = getattr(ancestor_private_key, "public_key", None)
            if callable(public_key_getter):
                public_key = public_key_getter()
            if public_key is None and ancestor_identity is not None:
                legacy_keypair = getattr(ancestor_identity, "legacy_keypair", None)
                public_key = getattr(legacy_keypair, "public_key", None)
            if not verify_mandate(
                receipt,
                public_key,
                parent_identity=ancestor_identity,
            ):
                raise RuntimeError(
                    "Persisted parent spawn mandate signature is invalid"
                )
            current_name = ancestor_name
            current_agent = ancestor

    async def _validate_durable_loaded_spawn_ancestors_under_lease(
        self,
        child_name: str,
        child_agent: KestrelAgent,
    ) -> None:
        """Re-read a spawned parent's full durable ancestry before publication.

        The synchronous preparation check proves signatures and the manager's
        current projection, but another host can revoke an already-loaded
        parent's receipt while that cache remains populated.  Callers own the
        A2A lifecycle writer, so one verified durable graph snapshot remains
        stable against local teardown through the following publication commit.
        """

        mandate = vars(child_agent).get("_persisted_spawn_mandate")
        if (
            not isinstance(mandate, SpawnMandate)
            or not mandate.parent_signature
            or not mandate.authority_committed
        ):
            return
        parent_matches = [
            (candidate_name, candidate)
            for candidate_name, candidate in self._agents.items()
            if mandate.parent_did in _loaded_agent_bound_dids(candidate)
        ]
        if len(parent_matches) != 1:
            # The synchronous authority validator reports the more specific
            # absent/ambiguous-parent error without performing a global read.
            return
        parent_name, parent = parent_matches[0]
        parent_receipt = vars(parent).get("_persisted_spawn_mandate")
        if not isinstance(parent_receipt, SpawnMandate):
            return
        if not parent_receipt.parent_signature or not parent_receipt.authority_committed:
            return

        relations = await self._verified_spawn_relations_under_lease()
        parent_did = _loaded_agent_did(parent)
        expected = (parent_receipt.parent_did, parent_name)
        relation = relations.get(parent_did or "")
        if relation is None:
            raise PersistedSpawnParentUnavailableError(
                f"Refusing descendant {child_name!r} publication because durable "
                "ancestor authority was revoked or expired"
            )
        if (
            relation[0] != expected[0]
            or self._canonical_agent_name(relation[1])
            != self._canonical_agent_name(expected[1])
        ):
            raise SpawnAuthorityGraphError(
                "Durable ancestor authority does not match loaded routing"
            )

    def _prepare_agent_authority(
        self, name: str, agent: KestrelAgent
    ) -> None:
        """Reserve verified durable authority before hosted readiness may fire.

        Callers hold the A2A lifecycle writer and manager state lock. The
        projection is deliberately committed before wake-capable ready hooks;
        unpublished cleanup withdraws it if any later onboarding stage fails.
        """

        agent_id = _loaded_agent_did(agent)
        if not isinstance(agent_id, str) or not agent_id:
            raise RuntimeError(
                f"Cannot prepare agent {name!r} without a concrete agent DID"
            )
        prepared = self._prepared_agent_names.get(agent_id)
        if prepared is not None and prepared != (name, agent):
            raise RuntimeError(
                "Cannot prepare an agent DID already owned by another private "
                f"registration: {agent_id!r}"
            )
        bound_name = self._agent_names.get(agent_id)
        if (
            bound_name is not None
            and self._agents.get(bound_name) is not agent
        ):
            raise RuntimeError(
                "Cannot prepare an agent DID already routed under a different "
                f"name: {agent_id!r} -> {bound_name!r}"
            )
        self._restore_persisted_spawn_authority(
            name,
            agent,
            agent_id,
        )
        self._prepared_agent_names[agent_id] = (name, agent)
        # Ready hooks can invoke agent-owned control features. Bind those
        # features to this host manager at the same boundary that projects
        # their verified authority; unpublished cleanup removes the binding
        # if readiness or onboarding does not commit.
        agent._agent_manager = self
        agent._agent_manager_authority_prepared = self

    async def _recover_interrupted_spawn_receipt(
        self,
        name: str,
        agent: KestrelAgent,
    ) -> None:
        """Repair only the crash window after a signed host witness commits.

        The host registry is an independent, durable, signed authority rail.
        If the process died after committing it but before replacing the
        child's unsigned inception edge, a hosted restart may copy that exact
        receipt back after verifying its slot, signature, and live parent.
        Direct child boot never invokes this repair boundary.
        """

        agent_id = _loaded_agent_did(agent)
        if not isinstance(agent_id, str) or not agent_id:
            return
        witness = self._spawn_authority_registry.get(agent_id)
        local_mandate = vars(agent).get("_persisted_spawn_mandate")
        if (
            witness is None
            or not witness.active
            or not witness.mandate.authority_committed
            or (
                isinstance(local_mandate, SpawnMandate)
                and bool(local_mandate.parent_signature)
                and local_mandate.authority_committed
            )
        ):
            return

        signed_provisional = (
            isinstance(local_mandate, SpawnMandate)
            and bool(local_mandate.parent_signature)
            and not local_mandate.authority_committed
        )

        admission = self._agent_operations.get(self._canonical_agent_name(name))
        candidate_config = (
            admission.spawn_candidate_config if admission is not None else None
        )
        if not isinstance(candidate_config, LocalAgentConfig):
            candidate_config = self._created_configs.get(name)
        if (
            witness.child_name.casefold() != name.casefold()
            or not isinstance(candidate_config, LocalAgentConfig)
            or not self._spawn_authority_registry.same_data_slot(
                candidate_config,
                witness.config,
            )
        ):
            raise RuntimeError(
                "Refusing interrupted spawn receipt repair for a different host slot"
            )
        if local_mandate is not None:
            if not isinstance(local_mandate, SpawnMandate):
                raise TypeError("persisted spawn authority must be a SpawnMandate")
            expected_local = copy.deepcopy(witness.mandate)
            if signed_provisional:
                expected_local.authority_committed = False
                expected_local.parent_signature = local_mandate.parent_signature
            else:
                expected_local.parent_signature = None
                if witness.proposal_created_at is not None:
                    expected_local.created_at = witness.proposal_created_at
            if local_mandate.to_dict() != expected_local.to_dict():
                raise RuntimeError(
                    "Refusing interrupted spawn receipt repair over changed local authority"
                )

        raw_storage = vars(agent).get("_raw_storage")
        graph = getattr(raw_storage, "graph", None)
        if graph is None:
            raise RuntimeError(
                "Cannot repair an interrupted spawn receipt without durable storage"
            )
        repaired_mandate = copy.deepcopy(witness.mandate)
        try:
            # The unsigned local edge did not arm the KestrelAgent preflight;
            # the signed provisional edge may have died before doing so.
            # Establish expiry custody before waiting on parent evidence or
            # performing the receipt repair itself.
            arm_host_authority_deadline(agent, repaired_mandate)
            if signed_provisional:
                # The host witness can prove the final scope, but it cannot
                # bless arbitrary child-owned graph bytes. Verify that the
                # exact provisional image was itself signed by the live parent
                # before replacing it with the host's committed receipt.
                await self._await_initializing_parent_evidence(name, agent)
                async with self._lock:
                    parent_candidates = list(self._agents.items())
                    for candidate_name, candidate in self._initializing_agents.items():
                        if not any(
                            candidate is published
                            for _published_name, published in parent_candidates
                        ):
                            parent_candidates.append((candidate_name, candidate))
                    parent_matches = [
                        (candidate_name, candidate)
                        for candidate_name, candidate in parent_candidates
                        if witness.parent_did in _loaded_agent_bound_dids(candidate)
                    ]
                    if len(parent_matches) != 1:
                        raise PersistedSpawnParentUnavailableError(
                            "Interrupted provisional spawn receipt has no unique "
                            "live parent authority"
                        )
                    _parent_name, parent = parent_matches[0]
                    parent_state = vars(parent)
                    parent_identity = parent_state.get("identity")
                    parent_private_key = parent_state.get("_private_key")
                    public_key = None
                    public_key_getter = getattr(
                        parent_private_key,
                        "public_key",
                        None,
                    )
                    if callable(public_key_getter):
                        public_key = public_key_getter()
                    if public_key is None and parent_identity is not None:
                        legacy_keypair = getattr(
                            parent_identity,
                            "legacy_keypair",
                            None,
                        )
                        public_key = getattr(legacy_keypair, "public_key", None)
                    if not verify_mandate(
                        local_mandate,
                        public_key,
                        parent_identity=parent_identity,
                    ):
                        raise RuntimeError(
                            "Interrupted provisional spawn receipt signature is invalid"
                        )
            vars(agent)["_persisted_spawn_mandate"] = repaired_mandate
            if not signed_provisional:
                await self._await_initializing_parent_evidence(name, agent)
            async with self._lock:
                self._restore_persisted_spawn_authority(
                    name,
                    agent,
                    agent_id,
                    project=False,
                    allow_initializing_parent=True,
                )
            await graph.add_trusted_cross_agent_edge(
                agent_id,
                witness.parent_did,
                "spawned_by",
                properties=repaired_mandate.to_edge_properties(),
            )
        except BaseException:
            vars(agent)["_persisted_spawn_mandate"] = local_mandate
            raise

    def _verify_agent_authority(
        self,
        name: str,
        agent: KestrelAgent,
        *,
        _verification_stack: Optional[set[int]] = None,
    ) -> None:
        """Validate durable authority without publishing its runtime caches.

        This is the early hosted-boot boundary used after storage opens but
        before any active provider/feature phase.  The later preparation step
        repeats the validation under the governance commit lock and projects
        the verified relation for readiness and publication.
        """

        verification_stack = (
            _verification_stack if _verification_stack is not None else set()
        )
        identity = id(agent)
        if identity in verification_stack:
            raise RuntimeError("Persisted spawn authority contains a cycle")
        verification_stack.add(identity)
        try:
            agent_id = _loaded_agent_did(agent)
            if not isinstance(agent_id, str) or not agent_id:
                raise RuntimeError(
                    f"Cannot verify agent {name!r} without a concrete agent DID"
                )
            mandate = vars(agent).get("_persisted_spawn_mandate")
            admission = self._agent_operations.get(
                self._canonical_agent_name(name)
            )
            candidate_config = (
                admission.spawn_candidate_config
                if admission is not None
                else None
            )
            if not isinstance(candidate_config, LocalAgentConfig):
                candidate_config = self._created_configs.get(name)
            host_witness = self._spawn_authority_registry.get(agent_id)
            pending_witness = self._spawn_authority_registry.pending_for_slot(
                child_name=name,
                config=(
                    candidate_config
                    if isinstance(candidate_config, LocalAgentConfig)
                    else None
                ),
            )
            owns_pending_witness = (
                pending_witness is not None
                and admission is not None
                and admission.kind in {"spawn", "direct-spawn-test"}
                and admission.spawn_authority_pending_id
                == pending_witness.reservation_id
            )
            if pending_witness is not None and not owns_pending_witness:
                raise RuntimeError(
                    "Refusing a child denied restart by pending spawn authority"
                )
            # A standalone root has no spawn relation. Its private manager can
            # share the host registry with sibling roots whose descendants are
            # free to reuse its runtime name. Only a configured or mandated
            # child participates in the registry's child-slot namespace.
            slot_witness = (
                self._spawn_authority_registry.authoritative_for_slot(
                    child_name=name,
                    config=(
                        candidate_config
                        if isinstance(candidate_config, LocalAgentConfig)
                        else None
                    ),
                )
                if self._startup_roster_enabled
                or isinstance(candidate_config, LocalAgentConfig)
                or isinstance(mandate, SpawnMandate)
                else None
            )
            if (
                slot_witness is not None
                and slot_witness.child_did != agent_id
            ):
                raise RuntimeError(
                    "host spawn witness binds this name or data slot to a "
                    "different child DID"
                )
            if host_witness is not None:
                if not host_witness.active:
                    raise RuntimeError(
                        "Refusing a child denied restart by its host spawn witness"
                    )
                if host_witness.child_name.casefold() != name.casefold():
                    raise RuntimeError(
                        "Host spawn witness names a different local child"
                    )
                if (
                    not isinstance(mandate, SpawnMandate)
                    or not mandate.parent_signature
                ):
                    raise RuntimeError(
                        "host spawn witness requires a matching signed local receipt"
                    )
                if mandate.to_dict() != host_witness.mandate.to_dict():
                    raise RuntimeError(
                        "Host spawn witness does not match the signed local receipt"
                    )
            if isinstance(mandate, SpawnMandate) and mandate.parent_signature:
                staged_parent_matches = [
                    (candidate_name, candidate)
                    for candidate_name, candidate in self._initializing_agents.items()
                    if candidate is not agent
                    and mandate.parent_did in _loaded_agent_bound_dids(candidate)
                ]
                if len(staged_parent_matches) > 1:
                    raise RuntimeError(
                        "Persisted spawn mandate parent identity is ambiguous"
                    )
                if staged_parent_matches:
                    parent_name, staged_parent = staged_parent_matches[0]
                    if (
                        vars(staged_parent).get(
                            "_agent_manager_authority_evidence_loaded"
                        )
                        is False
                    ):
                        raise PersistedSpawnParentUnavailableError(
                            "Refusing to verify signed child authority before "
                            "its initializing parent has loaded durable evidence"
                        )
                    self._verify_agent_authority(
                        parent_name,
                        staged_parent,
                        _verification_stack=verification_stack,
                    )

            self._restore_persisted_spawn_authority(
                name,
                agent,
                agent_id,
                project=False,
                allow_initializing_parent=True,
            )
            if not isinstance(mandate, SpawnMandate) or not mandate.parent_signature:
                return
            if host_witness is None:
                if isinstance(candidate_config, LocalAgentConfig):
                    # Backfill a verified pre-registry receipt once. Future
                    # boots can then distinguish it from a root even if the
                    # child-owned edge is lost.
                    self._spawn_authority_registry.record_active(
                        child_name=name,
                        child_did=agent_id,
                        mandate=mandate,
                        config=candidate_config,
                        max_authority_slots=self._max_spawned_agents,
                    )
                    # The batch cold-witness snapshot was taken before this
                    # legacy receipt acquired its first host record.  Give a
                    # finite backfill an independent deadline immediately: a
                    # later boot-phase failure withdraws the private candidate,
                    # but must not leave its new name/cap reservation immortal.
                    if mandate.ttl_seconds > 0:
                        self._ensure_spawn_lifecycle().arm_cold_authority_ttl(
                            name,
                            mandate,
                            authority_parent_did=mandate.parent_did,
                        )
            canonical_name = self._canonical_agent_name(name)
            existing = self._preflight_spawn_reservations.get(canonical_name)
            if existing is not None:
                if existing != (agent, agent_id):
                    raise RuntimeError(
                        f"Agent {name!r} has a conflicting authority preflight reservation"
                    )
                return
            # _restore_persisted_spawn_authority already evaluated the cap while
            # excluding only this candidate's (as-yet absent) reservation. Commit
            # the slot in the same manager-lock critical section as verification.
            self._preflight_spawn_reservations[canonical_name] = (agent, agent_id)
            agent._agent_manager_authority_reserved = self
        finally:
            verification_stack.remove(identity)

    async def _await_initializing_parent_evidence(
        self,
        name: str,
        agent: KestrelAgent,
        *,
        _wait_stack: Optional[set[int]] = None,
    ) -> None:
        """Wait for every staged ancestor's durable authority read.

        ``_initializing_agents`` is published before storage opens so hosted
        lifecycle ownership is visible early.  That visibility is not evidence
        that a candidate is a governing root.  A concurrently loading signed
        child therefore waits outside manager locks until each staged ancestor
        has crossed its durable-evidence callback.  Withdrawal wakes the same
        event while leaving the marker false, which fails the child closed.
        """

        mandate = vars(agent).get("_persisted_spawn_mandate")
        if not isinstance(mandate, SpawnMandate) or not mandate.parent_signature:
            return
        wait_stack = _wait_stack if _wait_stack is not None else set()
        identity = id(agent)
        if identity in wait_stack:
            raise RuntimeError("Persisted spawn authority contains a cycle")
        wait_stack.add(identity)
        try:
            await self._await_admitted_parent_candidate(
                name,
                mandate.parent_did,
            )
            staged_parent_matches = [
                (candidate_name, candidate)
                for candidate_name, candidate in self._initializing_agents.items()
                if candidate is not agent
                and mandate.parent_did in _loaded_agent_bound_dids(candidate)
            ]
            if len(staged_parent_matches) > 1:
                raise RuntimeError(
                    "Persisted spawn mandate parent identity is ambiguous"
                )
            if not staged_parent_matches:
                return
            parent_name, staged_parent = staged_parent_matches[0]
            parent_state = vars(staged_parent)
            evidence_loaded = parent_state.get(
                "_agent_manager_authority_evidence_loaded"
            )
            evidence_event = parent_state.get(
                "_agent_manager_authority_evidence_event"
            )
            if evidence_loaded is False:
                if not isinstance(evidence_event, asyncio.Event):
                    raise PersistedSpawnParentUnavailableError(
                        "Initializing parent has no durable authority evidence boundary"
                    )
                await evidence_event.wait()
                if (
                    vars(staged_parent).get(
                        "_agent_manager_authority_evidence_loaded"
                    )
                    is not True
                ):
                    raise PersistedSpawnParentUnavailableError(
                        "Initializing parent withdrew before loading durable authority"
                    )
            await self._await_initializing_parent_evidence(
                parent_name,
                staged_parent,
                _wait_stack=wait_stack,
            )
        finally:
            wait_stack.remove(identity)

    async def _await_admitted_parent_candidate(
        self,
        name: str,
        parent_did: str,
    ) -> None:
        """Wait for an already-admitted parent to resolve and become visible.

        An admission is published before its immutable anchor read. Snapshot
        the contemporaneous operations so a child cannot reject a valid parent
        merely because that read or subsequent construction lost the scheduler
        race. Failed operations wake the same boundaries and remain absent,
        preserving the later fail-closed parent lookup.
        """

        canonical_name = self._canonical_agent_name(name)
        async with self._lock:
            visible_parent_candidates = {
                id(candidate): candidate
                for candidate_name, candidate in (
                    tuple(self._agents.items())
                    + tuple(self._initializing_agents.items())
                )
                if self._canonical_agent_name(candidate_name) != canonical_name
                and parent_did in _loaded_agent_bound_dids(candidate)
            }
            if len(visible_parent_candidates) > 1:
                raise RuntimeError(
                    "Persisted spawn mandate parent identity is ambiguous"
                )
            if visible_parent_candidates:
                return
            contemporaries = [
                candidate
                for candidate in self._agent_operations.values()
                if candidate.canonical_name != canonical_name
            ]
        unresolved = [
            candidate.agent_id_resolution_event
            for candidate in contemporaries
            if candidate.agent_id_resolution_event is not None
            and not candidate.agent_id_resolution_event.is_set()
        ]
        if unresolved:
            await asyncio.gather(*(event.wait() for event in unresolved))
        matching = [
            candidate
            for candidate in contemporaries
            if candidate.resolved_agent_id == parent_did
        ]
        if len(matching) > 1:
            raise RuntimeError(
                "Persisted spawn mandate parent identity is ambiguous"
            )
        if not matching:
            return
        staged = matching[0].candidate_staged_event
        if staged is not None and not staged.is_set():
            await staged.wait()

    async def _await_initializing_parent_publication(
        self,
        name: str,
        agent: KestrelAgent,
    ) -> None:
        """Join a verified dynamic parent's routing publication.

        Dynamic loads initialize independently.  A signed child can therefore
        finish active boot after its parent's durable evidence is verified but
        before that parent publishes.  Authority projection intentionally reads
        only routable parents, so wait outside all manager/A2A locks for the
        initializing parent to publish or withdraw before entering that commit.
        Fleet batch startup does not call this helper; it already registers its
        fully initialized candidates in deterministic parent-first order.
        """

        mandate = vars(agent).get("_persisted_spawn_mandate")
        if not isinstance(mandate, SpawnMandate) or not mandate.parent_signature:
            return
        parent_matches = [
            (candidate_name, candidate)
            for candidate_name, candidate in self._initializing_agents.items()
            if candidate is not agent
            and mandate.parent_did in _loaded_agent_bound_dids(candidate)
        ]
        if len(parent_matches) > 1:
            raise RuntimeError("Persisted spawn mandate parent identity is ambiguous")
        if not parent_matches:
            return
        parent_name, parent = parent_matches[0]
        publication_event = vars(parent).get("_agent_manager_publication_event")
        if not isinstance(publication_event, asyncio.Event):
            raise PersistedSpawnParentUnavailableError(
                "Initializing parent has no routing publication boundary"
            )
        if self._agents.get(parent_name) is not parent:
            await publication_event.wait()
        if (
            vars(parent).get("_agent_manager_published") is not True
            or self._agents.get(parent_name) is not parent
        ):
            raise PersistedSpawnParentUnavailableError(
                "Initializing parent withdrew before routing publication"
            )

    def _release_preflight_spawn_reservation(
        self,
        name: str,
        agent: KestrelAgent,
        agent_id: Optional[str],
    ) -> None:
        """Release only the exact private reservation owned by ``agent``."""

        canonical_name = self._canonical_agent_name(name)
        reservation = self._preflight_spawn_reservations.get(canonical_name)
        if reservation == (agent, agent_id):
            self._preflight_spawn_reservations.pop(canonical_name, None)
        if vars(agent).get("_agent_manager_authority_reserved") is self:
            agent._agent_manager_authority_reserved = None

    def _provisional_spawn_authority_slots(self) -> int:
        """Projected child rows still owned by live spawn reservations."""

        projected_names = {
            self._canonical_agent_name(name)
            for name in self._child_mandates
        }
        provisional = 0
        for admission in self._agent_operations.values():
            if not (
                admission.provisional_spawn_authority
                and admission.spawn_slot_active
            ):
                continue
            if admission.canonical_name not in projected_names:
                raise RuntimeError(
                    "Provisional spawn authority is missing its child projection"
                )
            provisional += 1
        return provisional

    def _spawn_cap_slots_in_use(self) -> int:
        """Count projected, pending, and cold-preflight authority once each."""

        pending_authority = self._spawn_authority_registry.pending()
        live_pending_ids = {
            admission.spawn_authority_pending_id
            for admission in self._agent_operations.values()
            if admission.spawn_slot_active
            and admission.spawn_authority_pending_id is not None
        }
        cold_pending_slots = sum(
            1
            for reservation in pending_authority
            if reservation.reservation_id not in live_pending_ids
        )
        durable_child_dids = {
            witness.child_did
            for witness in self.active_spawn_authority_witnesses()
        }
        projected_child_dids = set(durable_child_dids)
        unbound_projected_names: set[str] = set()
        projected_names: set[str] = set()
        for child_name, mandate in self._child_mandates.items():
            projected_names.add(self._canonical_agent_name(child_name))
            child_did = getattr(mandate, "child_did", None)
            if isinstance(child_did, str) and child_did:
                projected_child_dids.add(child_did)
            else:
                # Compatibility fixtures and a corrupt in-memory projection
                # still consume a slot; never let malformed authority widen
                # the fleet cap.
                unbound_projected_names.add(
                    self._canonical_agent_name(child_name)
                )
        projected_pending_slots = sum(
            1
            for admission in self._agent_operations.values()
            if admission.spawn_slot_active
            and (
                (
                    admission.provisional_spawn_authority
                    and admission.canonical_name in projected_names
                )
                or admission.spawn_authority_witness_did
                in durable_child_dids
            )
        )
        unprojected_preflight_slots = sum(
            1
            for canonical_name, (_agent, child_did) in (
                self._preflight_spawn_reservations.items()
            )
            if child_did not in projected_child_dids
            and canonical_name not in unbound_projected_names
        )
        return (
            len(projected_child_dids)
            + len(unbound_projected_names)
            + self._pending_spawns
            + cold_pending_slots
            + unprojected_preflight_slots
            - projected_pending_slots
        )

    def active_spawn_authority_witnesses(
        self,
    ) -> tuple[SpawnAuthorityWitness, ...]:
        """Return the durable authorities that still permit child restart."""

        return tuple(
            witness
            for witness in self._spawn_authority_registry.records()
            if witness.active
        )

    def unsettled_spawn_authority_witnesses(
        self,
    ) -> tuple[SpawnAuthorityWitness, ...]:
        """Return active or retiring authority still needing terminal custody."""

        return tuple(
            witness
            for witness in self._spawn_authority_registry.records()
            if not witness.retired
        )

    def _spawned_descendant_names(
        self,
        parent_dids: set[str],
    ) -> set[str]:
        """Project live and restartable direct children for parent identities."""

        descendants = {
            child_name
            for parent_did in parent_dids
            for child_name in self._parent_children.get(parent_did, ())
        }
        descendants.update(
            witness.child_name
            for witness in self.active_spawn_authority_witnesses()
            if witness.parent_did in parent_dids
        )
        return descendants

    def _retained_spawn_cleanup_slots(self) -> int:
        """Cap slots retained by quarantine rather than active spawn owners.

        ``_pending_spawns`` includes both ordinary in-flight reservations and
        failed-cleanup reservations transferred to quarantine. Cold restoration
        is allowed to arbitrate ahead of the former (the active spawn becomes
        the rollback loser at governance commit), but it must never bypass the
        latter because that child is still live and has no active admission
        left to lose.

        Callers that participate in async admission hold ``_lock``. Direct
        registration is a synchronous compatibility seam and observes the same
        event-loop-atomic snapshot.
        """

        active_slots = sum(
            1
            for admission in self._agent_operations.values()
            if admission.spawn_slot_active
        )
        retained = self._pending_spawns - active_slots
        if retained < 0:
            raise RuntimeError("Spawn cap reservation accounting underflowed")
        return retained

    def _committed_spawn_cap_slots(self) -> int:
        """Count live receipts and cold persistent registrations once each."""

        names = {
            self._canonical_agent_name(name)
            for name in self._child_mandates
        }
        names.update(self._persistent_spawn_registrations)
        return len(names)

    @staticmethod
    async def _run_hosted_agent_ready_hooks(agent: KestrelAgent) -> None:
        """Cross the deferred ready boundary for a concrete Kestrel agent."""

        complete = getattr(type(agent), "complete_deferred_agent_readiness", None)
        bound_complete = None
        if complete is not None:
            bound_complete = lambda: complete(agent)
        else:
            # Some host-bound compatibility objects expose the seam directly
            # on the instance. Read ``vars`` so a MagicMock cannot fabricate
            # readiness capability merely because an attribute was queried.
            instance_complete = vars(agent).get(
                "complete_deferred_agent_readiness"
            )
            if callable(instance_complete):
                bound_complete = instance_complete
        if bound_complete is not None:
            gate = getattr(agent, "_host_context_publication_gate", None)
            if gate is None or gate.is_set():
                await bound_complete()
            # A closed server-owned context gate keeps the hook deferred for
            # the server's post-publication sweep. Authority is already
            # admitted, but cognition cannot precede host policy publication.
            return
        ready = getattr(type(agent), "run_agent_ready_hooks", None)
        if ready is not None:
            await ready(agent)

    @staticmethod
    def _spawn_admission_deadline(agent: KestrelAgent) -> Optional[float]:
        """Return one monotonic deadline for an ephemeral signed admission."""

        mandate = vars(agent).get("_persisted_spawn_mandate")
        if (
            not isinstance(mandate, SpawnMandate)
            or not mandate.parent_signature
            or mandate.ttl_seconds <= 0
        ):
            return None
        owned_deadline = vars(agent).get("_host_authority_deadline_monotonic")
        if isinstance(owned_deadline, (int, float)) and not isinstance(
            owned_deadline, bool
        ):
            return float(owned_deadline)
        remaining = remaining_spawn_ttl_seconds(
            mandate.created_at,
            mandate.ttl_seconds,
        )
        return asyncio.get_running_loop().time() + remaining

    @staticmethod
    def _require_spawn_admission_time(
        deadline: Optional[float],
        *,
        phase: str,
        agent: KestrelAgent,
    ) -> None:
        """Refuse a stage boundary past ``agent``'s signed deadline.

        The expiry raised here is the caller's to roll back, so the watchdog
        armed for the same deadline is expired now rather than left to cancel
        the caller during that rollback.
        """

        if (
            deadline is not None
            and asyncio.get_running_loop().time() >= deadline
        ):
            expire_host_authority_deadline(agent)
            raise PersistedSpawnMandateExpiredError(
                f"Persisted spawn mandate expired before {phase}"
            )

    async def _await_before_spawn_admission_deadline(
        self,
        operation: Callable[[], Awaitable[object]],
        *,
        deadline: Optional[float],
        phase: str,
        agent: KestrelAgent,
        on_expiry: Optional[Callable[[], None]] = None,
        admission: Optional[AgentOperationAdmission] = None,
    ) -> object:
        """Run one admission await without resetting the signed deadline.

        ``asyncio.wait_for`` waits for a cancellation-suppressing coroutine to
        finish.  That is unsafe at an authority boundary: an already-published
        child would remain routable after its signed lifetime. Race an owned
        task against the deadline instead, fence synchronously, and then join
        cancellation-resistant work before destructive cleanup can overtake it.
        """
        from kestrel_sovereign.execution_custody import execution_observation_error

        def expiry_with_originals(expiry, *errors):
            observed = execution_observation_error(*errors)
            if observed is not None and is_execution_control_error(observed):
                return execution_finite_error(expiry, observed)
            if observed is not None:
                # This expiry is a fresh private typed refusal. Do not append
                # independent failures to a shared hook/fence source graph.
                expiry.__cause__ = observed
            return expiry

        if deadline is None:
            return await operation()
        try:
            self._require_spawn_admission_time(
                deadline, phase=phase, agent=agent
            )
        except PersistedSpawnMandateExpiredError as expiry:
            if on_expiry is not None:
                try:
                    on_expiry()
                except BaseException as error:
                    raise expiry_with_originals(expiry, error)
            raise
        remaining = deadline - asyncio.get_running_loop().time()
        receipt = OwnedTaskAdmission()
        try:
            task = create_owned_task(operation(), name=f"spawn_admission:{phase}",
                                     retain_originals=True, admission=receipt)
        except BaseException as opening:
            task = receipt.task
            observed = []
            failure = None
            if task is not None:
                _, failure = await await_lifecycle_task_completion(task, withdrawals=observed)
            raise execution_observation_error(opening, failure, *observed)
        publications = []
        if admission is not None:
            self._admission_delegate_tasks[task] = admission

            def retire_delegate(completed: asyncio.Task) -> None:
                self._admission_delegate_tasks.pop(completed, None)

            try:
                task.add_done_callback(retire_delegate)
            except BaseException as error:
                publications.append(error)
        try:
            try:
                done, _pending = await asyncio.wait(
                    {task}, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
                )
            except BaseException as observation:
                # asyncio.wait itself publishes/removes completion observers.
                # Failure there cannot abandon the already accepted hook.
                task.cancel()
                originals, withdrawals = [*publications, observation], []
                if asyncio.get_running_loop().time() >= deadline:
                    expiry = PersistedSpawnMandateExpiredError(
                        f"Persisted spawn mandate expired during {phase}"
                    )
                    originals.append(expiry)
                    if on_expiry is not None:
                        try:
                            on_expiry()
                        except BaseException as error:
                            originals.append(error)
                try:
                    _, failure = await await_lifecycle_task_completion(task, withdrawals=withdrawals)
                except BaseException as error:
                    failure = error
                if (isinstance(observation, asyncio.CancelledError)
                        and not publications
                        and not any(is_execution_control_error(error) for error in (observation, failure))):
                    # Preserve the established plain-caller cancellation policy.
                    # A genuine native source cancellation is not that policy.
                    raise observation
                raise execution_observation_error(*originals, failure, *withdrawals)
            if task not in done:
                task.cancel()
                try:
                    self._retain_expired_admission_operation(task)
                except BaseException as error:
                    publications.append(error)
                fence_failure = None
                if on_expiry is not None:
                    try:
                        on_expiry()
                    except BaseException as error:
                        fence_failure = error
                # Neither bookkeeping publication nor the fence callback may
                # let destructive cleanup overtake this accepted original.
                withdrawals = []
                try:
                    _cancelled, failure = await await_lifecycle_task_completion(task, withdrawals=withdrawals)
                except BaseException as error:
                    failure = error
                if failure is not None:
                    logger.warning(
                        "Expired spawn admission work ended with %s during %s",
                        type(failure).__name__, phase,
                    )
                expiry = PersistedSpawnMandateExpiredError(
                    f"Persisted spawn mandate expired during {phase}"
                )
                raise expiry_with_originals(expiry, *publications, fence_failure, failure, *withdrawals)
            failure = owned_task_error(task)
            if failure is not None:
                raise execution_observation_error(*publications, failure)
            result = task.result()
            # A just-late result may not reopen signed admission, even if
            # reporting its bookkeeping had failed independently.
            try:
                self._require_spawn_admission_time(deadline, phase=phase, agent=agent)
            except PersistedSpawnMandateExpiredError as expiry:
                fence_failure = None
                if on_expiry is not None:
                    try:
                        on_expiry()
                    except BaseException as error:
                        fence_failure = error
                raise expiry_with_originals(expiry, *publications, fence_failure)
            if publications:
                raise execution_observation_error(*publications)
            return result
        finally:
            if task.done():
                # A failed observer cannot leave settled delegate/expiry
                # bookkeeping behind after this owner physically joined it.
                self._admission_delegate_tasks.pop(task, None)
                self._expired_admission_operations.discard(task)

    def _retain_expired_admission_operation(self, task: asyncio.Task) -> None:
        """Own a cancellation-resistant operation beyond its expired wait."""

        self._expired_admission_operations.add(task)

        def retire(completed: asyncio.Task) -> None:
            self._expired_admission_operations.discard(completed)
            # Cache the first actual cancellation carrier before asyncio can
            # discard its native provenance on a subsequent exception() read.
            owned_task_error(completed)

        task.add_done_callback(retire)

    def _fence_agent_route(
        self, name: str, agent: KestrelAgent
    ) -> None:
        """Synchronously revoke one exact child's public routing authority."""

        canonical_name = self._canonical_agent_name(name)
        candidates = (
            self._agents.get(name),
            self._onboarding_agents.get(name),
            self._initializing_agents.get(name),
        )
        prepared = self._prepared_agent_names.get(_loaded_agent_did(agent) or "")
        admission = self._agent_operations.get(canonical_name)
        if (
            any(candidate is agent for candidate in candidates)
            or (prepared is not None and prepared == (name, agent))
            or (admission is not None and admission.child is agent)
        ):
            self._fenced_agent_routes[canonical_name] = agent

    def _clear_withdrawn_agent_route_fence(self, name: str, agent: KestrelAgent) -> None:
        """Drop only the removed routing owner's fence, never cleanup custody."""
        if self._published_agent_binding(name)[1] is agent:
            raise RuntimeError("Withdraw original public routing before clearing its fence")
        canonical_name = self._canonical_agent_name(name)
        if self._fenced_agent_routes.get(canonical_name) is agent:
            self._fenced_agent_routes.pop(canonical_name, None)

    def fence_expired_spawn_routes(
        self,
        targets: tuple[tuple[str, str], ...],
    ) -> None:
        """Withdraw exact expired routes while their cleanup remains retryable."""

        if not isinstance(targets, tuple):
            raise TypeError("expired spawn route targets must be a tuple")
        resolved: list[tuple[str, KestrelAgent]] = []
        for target in targets:
            if not isinstance(target, tuple) or len(target) != 2:
                raise TypeError("expired spawn route target must be a name/DID tuple")
            child_name, child_did = target
            if not isinstance(child_name, str) or not child_name:
                raise TypeError("expired spawn route name must be non-empty")
            if not isinstance(child_did, str) or not child_did:
                raise TypeError("expired spawn route DID must be non-empty")
            agent = self._get_agent_for_lifecycle(child_name)
            if agent is None:
                continue
            if _loaded_agent_did(agent) != child_did:
                raise RuntimeError("Refusing to fence a different spawned child")
            resolved.append((child_name, agent))
        for child_name, agent in resolved:
            self._fence_agent_route(child_name, agent)

    def _agent_route_is_fenced(self, name: str, agent: object) -> bool:
        return (
            self._fenced_agent_routes.get(
                self._canonical_agent_name(name)
            )
            is agent
        )

    def _expire_host_authority_candidate(
        self,
        name: str,
        agent: KestrelAgent,
        *,
        raising_task: Optional[asyncio.Task] = None,
    ) -> None:
        """Fence expiry now; clean a batch-orphaned private boot independently.

        ``raising_task`` raised the precise expiry itself and owns its
        rollback, so it is never cancelled here.
        """

        self._fence_agent_route(name, agent)
        if not self._agent_route_is_fenced(name, agent):
            # Ignore a stale timer from an earlier occupant after this routing
            # name has completed release and become eligible for reuse.
            return
        admission = self._agent_operations.get(self._canonical_agent_name(name))
        if admission is not None:
            if admission.published:
                # Published readiness owns receipt-first rollback. Starting the
                # private-candidate cleanup here would race that rollback and
                # assign destructive custody twice.
                return
            admission.host_authority_expired = True
            # Active boot normally cancels its own task below. Once initialize
            # has returned, however, the candidate can remain private while a
            # batch waits for a sibling or a dynamic child waits for its parent
            # to publish. Cancel the admission owner so that exact load/spawn
            # path performs its cancellation-safe unpublished cleanup.
            owner_task = admission.owner_task
            if raising_task is not None and owner_task is raising_task:
                # The owner raised the precise expiry and rolls back from that
                # exception. Cancelling it too would surface as a
                # CancelledError at its rollback's first await (#3629).
                return
            if isinstance(owner_task, asyncio.Task) and not owner_task.done():
                owner_task.cancel()
                return
        active_boot = vars(agent).get("_host_authority_active_boot_task")
        if isinstance(active_boot, asyncio.Task) and not active_boot.done():
            # The KestrelAgent watchdog cancels this owner immediately after
            # the callback returns. Its load/spawn exception path owns receipt
            # rollback and runtime shutdown.
            return
        existing = vars(agent).get("_host_authority_expiry_cleanup_task")
        if isinstance(existing, asyncio.Task):
            return
        cleanup = asyncio.create_task(
            self._discard_unpublished_initialized_agent(name, agent),
            name=f"expired_spawn_admission_cleanup:{name}",
        )
        agent._host_authority_expiry_cleanup_task = cleanup

        def observe(completed: asyncio.Task) -> None:
            try:
                completed.exception()
            except (asyncio.CancelledError, Exception):
                pass

        cleanup.add_done_callback(observe)

    @asynccontextmanager
    async def _a2a_writer_before_spawn_admission_deadline(
        self,
        *,
        deadline: Optional[float],
        phase: str,
        agent: KestrelAgent,
    ):
        """Acquire the publication writer inside the same signed lifetime."""

        acquired = False

        async def acquire() -> None:
            nonlocal acquired
            await self._a2a_lifecycle_lock.acquire()
            acquired = True

        try:
            await self._await_before_spawn_admission_deadline(
                acquire,
                deadline=deadline,
                phase=phase,
                agent=agent,
            )
            yield
        finally:
            if acquired:
                self._a2a_lifecycle_lock.release()

    async def _run_hosted_agent_ready_hooks_before_mandate_expiry(
        self,
        name: str,
        agent: KestrelAgent,
        *,
        deadline: Optional[float],
        admission: AgentOperationAdmission,
        withdrawals: list[BaseException] | None = None,
    ) -> None:
        """Keep wake-capable readiness inside a signed ephemeral lifetime.

        Authority is projected before ready hooks so they can observe the
        child's restrictions, but publication/TTL commit happens afterward.
        Bound that otherwise-unarmed interval with the receipt's exact
        remaining lifetime. ``wait_for`` delivers cancellation to the hook at
        the deadline and joins its cleanup before onboarding rolls back.
        """

        if deadline is None:
            task = asyncio.create_task(
                self._run_hosted_agent_ready_hooks(agent),
                name=f"agent_deferred_readiness:{name}",
            )
            caller_cancelled, failure = await await_lifecycle_task_completion(
                task, withdrawals=withdrawals,
            )
            if failure is not None and is_execution_control_error(failure):
                raise execution_finite_error(failure)
            if isinstance(failure, asyncio.CancelledError):
                # Ready hooks are best-effort after publication. A compatible
                # agent can surface a hook-owned cancellation instead of
                # consuming it internally; that must not turn a committed
                # route into a reported load failure.
                logger.warning(
                    "Deferred best-effort readiness cancelled for published "
                    "agent %r; preserving the committed load",
                    name,
                )
                return
            if failure is not None:
                raise failure
            if caller_cancelled:
                logger.info(
                    "Agent %r finished deferred readiness after caller "
                    "cancellation; preserving the committed load result",
                    name,
                )
            return

        await self._await_before_spawn_admission_deadline(
            lambda: self._run_hosted_agent_ready_hooks(agent),
            deadline=deadline,
            phase="agent readiness",
            agent=agent,
            on_expiry=lambda: self._fence_agent_route(name, agent),
            admission=admission,
        )

    async def _rollback_published_agent_after_readiness_failure(
        self,
        name: str,
        agent: KestrelAgent,
        admission: AgentOperationAdmission,
        *,
        scheduler_lifecycle_lock_held: bool = False,
        withdrawals: list[BaseException] | None = None,
    ) -> bool:
        """Cascade one published candidate after its ready boundary fails.

        Ready hooks run only after host onboarding and routing publication
        commit.  A hook may therefore have created descendants before it
        fails or its signed deadline expires.  Tear those descendants down
        first, then withdraw the candidate, so failure cannot strand a
        routable orphan.  The cleanup task is joined cancellation-safely.
        """

        async def rollback() -> None:
            failures: list[BaseException] = []
            rollback_admission = (
                admission
                if admission.kind in {"spawn", "direct-spawn-test"}
                else None
            )
            receipt_revoked = rollback_admission is None
            if rollback_admission is not None:
                try:
                    await self._downgrade_uncommitted_spawn_receipt(
                        rollback_admission,
                        agent,
                    )
                    receipt_revoked = True
                except BaseException as error:
                    # The signed receipt lives in the child's graph. Never
                    # close that graph (or its runtime) until the exact durable
                    # authority edge has been downgraded. The outer spawn owner
                    # retains the witness and will retry through its handoff.
                    failures.append(error)
            agent_id = _loaded_agent_did(agent)
            if receipt_revoked and isinstance(agent_id, str) and agent_id:
                try:
                    await self.terminate_children(agent_id)
                except BaseException as error:
                    # A typed descendant terminal outcome can mean the child
                    # was already removed but a refund/reconciliation step
                    # failed. It must not strand the rejected parent routable.
                    failures.append(error)
            if receipt_revoked:
                try:
                    removed = await self.remove_agent(
                        name,
                        offboard_runtime=rollback_admission is not None,
                        _spawn_rollback_admission=rollback_admission,
                        _scheduler_lifecycle_lock_held=(
                            scheduler_lifecycle_lock_held
                        ),
                        _preserve_scheduler_authority=(
                            scheduler_lifecycle_lock_held
                        ),
                    )
                    if not removed and self._agents.get(name) is agent:
                        raise RuntimeError(
                            f"Readiness rollback did not withdraw agent {name!r}"
                        )
                except BaseException as error:
                    no_hosted_cancellation = (
                        _uncommitted_spawn_not_hosted_cancellation(error)
                        if rollback_admission is not None
                        else None
                    )
                    if no_hosted_cancellation is None:
                        failures.append(error)
                    elif no_hosted_cancellation:
                        failures.extend(
                            item for item in _explicit_control_chain(error)
                            if isinstance(item, asyncio.CancelledError)
                        )
            if failures:
                _raise_lifecycle_outcomes(
                    "Readiness rollback encountered cleanup failures",
                    failures,
                )

        observed = withdrawals if withdrawals is not None else []
        _result, failure = await self._join_spawn_rollback_phase(
            rollback(), phase="agent_readiness_rollback", admission=admission,
            withdrawals=observed,
        )
        if failure is not None:
            raise execution_finite_error(
                failure, *observed, retain_originals=True,
                isolate_control_originals=True,
            )
        return bool(observed)

    async def _finish_published_agent_readiness(
        self,
        name: str,
        agent: KestrelAgent,
        admission: AgentOperationAdmission,
        *,
        deadline: Optional[float],
        failure_description: str,
        scheduler_lifecycle_lock_held: bool = False,
        withdrawals: list[BaseException] | None = None,
    ) -> None:
        """Run post-publication readiness or cascade its published effects."""

        try:
            await self._run_hosted_agent_ready_hooks_before_mandate_expiry(
                name,
                agent,
                deadline=deadline,
                admission=admission,
                withdrawals=withdrawals,
            )
            # Ready hooks are wake-capable and may remove their own agent; a
            # concurrent DELETE/shutdown can do the same while the hook awaits.
            # Re-enter the topology writer and verify the exact object before
            # load/create reports success or persists a resurrecting config.
            async def verify_publication() -> None:
                async with self._a2a_lifecycle_lock:
                    async with self._lock:
                        if (
                            self.get_agent(name) is not agent
                            or not admission.published
                            or not self._operation_is_admitted(admission)
                        ):
                            raise RuntimeError(
                                f"Agent {name!r} was withdrawn during readiness"
                            )

            verification = asyncio.create_task(
                verify_publication(),
                name=f"agent_readiness_publication_check:{name}",
            )
            _verification_cancelled, verification_failure = (
                await self._await_before_spawn_admission_deadline(
                    lambda: await_lifecycle_task_completion(verification, withdrawals=withdrawals),
                    deadline=deadline,
                    phase="agent readiness publication verification",
                    agent=agent,
                    on_expiry=lambda: self._fence_agent_route(
                        name, agent
                    ),
                    admission=admission,
                )
            )
            if verification_failure is not None:
                raise verification_failure
        except BaseException as readiness_failure:
            cleanup_withdrawals: list[BaseException] = []
            cleanup_failure: BaseException | None = None
            try:
                await self._rollback_published_agent_after_readiness_failure(
                    name,
                    agent,
                    admission,
                    scheduler_lifecycle_lock_held=(
                        scheduler_lifecycle_lock_held
                    ),
                    withdrawals=cleanup_withdrawals,
                )
            except BaseException as error:
                cleanup_failure = error
            if self.get_agent(name) is not agent:
                admission.published = False
            outcomes = [readiness_failure, *cleanup_withdrawals]
            if cleanup_failure is not None:
                outcomes.append(cleanup_failure)
            if any(is_execution_control_error(error) for error in outcomes):
                raise execution_finite_error(
                    *outcomes, retain_originals=True,
                    isolate_control_originals=True,
                )
            _raise_lifecycle_outcomes(failure_description, outcomes)

    async def _run_host_onboarding_before_mandate_expiry(
        self,
        name: str,
        agent: KestrelAgent,
        *,
        deadline: Optional[float],
    ) -> None:
        """Keep private host integration inside a signed child lifetime."""

        await self._await_before_spawn_admission_deadline(
            lambda: self._on_agent_registered(name, agent),
            deadline=deadline,
            phase="onboarding",
            agent=agent,
        )

    def _commit_restored_child_ttl(
        self, name: str, agent: KestrelAgent
    ) -> None:
        """Validate and arm an adopted TTL before scheduler publication."""

        mandate = vars(agent).get("_persisted_spawn_mandate")
        if not isinstance(mandate, SpawnMandate) or not mandate.parent_signature:
            return
        admission = self._agent_operations.get(self._canonical_agent_name(name))
        if (
            admission is not None
            and admission.kind in {"spawn", "direct-spawn-test"}
            and not admission.committed
        ):
            return
        self._ensure_spawn_lifecycle().arm_restored_child_ttl(
            name,
            expected_child_did=_loaded_agent_did(agent),
        )
        disarm_host_authority_deadline(agent)

    def record_expired_spawn_retirement(
        self,
        child_name: str,
        *,
        expected_child_did: str,
        data_dir: Optional[Path] = None,
    ) -> Optional[Path]:
        """Persist a fail-closed tombstone for config-less auto-discovery.

        Spawn TTL termination intentionally retains the primary agent database.
        Without a separate terminal marker, config-less startup discovers that
        database again and retries a receipt which has already expired.  Bind
        the marker to the exact child DID and create it only after routing and
        parental authority have both been withdrawn.
        """

        if not isinstance(child_name, str) or not child_name:
            raise TypeError("retired spawn name must be a non-empty string")
        if not isinstance(expected_child_did, str) or not expected_child_did:
            raise TypeError("retired spawn DID must be a non-empty string")
        if self._get_agent_for_lifecycle(child_name) is not None:
            raise RuntimeError("Refusing to retire a still-routable spawned agent")
        if self.get_mandate(child_name) is not None:
            raise RuntimeError("Refusing to retire active spawned authority")

        # Retire the independent host authority even when the child has no
        # discoverable local database (test doubles, external storage, or
        # already-offboarded runtime). This is the load-bearing restart fence.
        self._spawn_authority_registry.retire(
            child_name=child_name,
            child_did=expected_child_did,
        )

        resolved_dir = (
            Path(data_dir)
            if data_dir is not None
            else self._base_data_dir / "agent_data" / child_name
        )
        if not resolved_dir.is_dir() or not (
            resolved_dir / "kestrel_prime.db"
        ).is_file():
            # Nothing here can be found by config-less auto-discovery. Test
            # doubles and already-deprovisioned children legitimately take
            # this path; no tombstone is needed when no discoverable database
            # remains.
            return None
        marker = resolved_dir / RETIRED_SPAWN_MARKER
        payload = f"{expected_child_did}\n"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            descriptor = os.open(marker, flags, 0o600)
        except FileExistsError:
            if marker.is_file() and marker.read_text(encoding="utf-8") == payload:
                self._fsync_spawn_retirement_directory(resolved_dir)
                return marker
            # A name/data-directory can legitimately be reused after a prior
            # identity was retired. Replace its stale tombstone only after the
            # database itself proves that this expiry owner names the current
            # identity; otherwise an old lifecycle callback could retire a new
            # same-name agent. The temporary file is durable before the atomic
            # rename, and the directory fsync below makes that rename durable.
            anchored_did = read_anchor_agent_did_sync(
                str(resolved_dir),
                mode=AgentDIDLookupMode.INSPECTION,
            )
            if anchored_did != expected_child_did:
                raise RuntimeError(
                    "Retired spawn marker conflicts with the current database identity"
                ) from None
            temp_descriptor, temp_name = tempfile.mkstemp(
                prefix=f".{RETIRED_SPAWN_MARKER}.",
                dir=resolved_dir,
            )
            temp_path = Path(temp_name)
            try:
                with os.fdopen(temp_descriptor, "w", encoding="utf-8") as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp_path, marker)
            finally:
                temp_path.unlink(missing_ok=True)
            self._fsync_spawn_retirement_directory(resolved_dir)
            return marker
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        self._fsync_spawn_retirement_directory(resolved_dir)
        return marker

    def begin_terminal_spawn_retirement(
        self,
        child_name: str,
        *,
        expected_child_did: str,
    ) -> bool:
        """Persist restart denial before terminal lifecycle removal starts.

        This intent deliberately precedes routing and parent-edge withdrawal.
        A process crash after the manager removes the child but before the
        final tombstone is therefore fail-closed instead of resurrecting a
        COMPLETED, FAILED, or expired child at the next boot.
        """

        return self.begin_terminal_spawn_retirements(
            ((child_name, expected_child_did),)
        )[(child_name, expected_child_did)]

    def begin_terminal_spawn_retirements(
        self,
        targets: tuple[tuple[str, str], ...],
    ) -> dict[tuple[str, str], bool]:
        """Persist one complete terminal cascade before removing any child."""

        if not isinstance(targets, tuple):
            raise TypeError("retiring spawn targets must be a tuple")
        for child_name, expected_child_did in targets:
            if not isinstance(child_name, str) or not child_name:
                raise TypeError("retiring spawn name must be a non-empty string")
            if not isinstance(expected_child_did, str) or not expected_child_did:
                raise TypeError("retiring spawn DID must be a non-empty string")
            agent = self._get_agent_for_lifecycle(child_name)
            if agent is None:
                # A concurrent manager removal can win immediately before the
                # lifecycle finalizer acquires custody. The exact host witness
                # is still sufficient to close restart; an absent witness is a
                # legacy child with no independent authority record to advance.
                continue
            if _loaded_agent_did(agent) != expected_child_did:
                raise RuntimeError(
                    "Refusing retirement intent for a different child"
                )
            mandate = self.get_mandate(child_name)
            if (
                not isinstance(mandate, SpawnMandate)
                or mandate.child_did != expected_child_did
            ):
                raise RuntimeError(
                    "Refusing retirement intent without active authority"
                )

        admissions = self._spawn_authority_registry.admit_retirements(
            targets=targets
        )
        return {
            target: transitioned
            for target, (_exists, transitioned) in admissions.items()
        }

    def cancel_terminal_spawn_retirement(
        self,
        child_name: str,
        *,
        expected_child_did: str,
    ) -> bool:
        """Reopen restart only after the manager proves the child stayed live."""

        agent = self._get_agent_for_lifecycle(child_name)
        if agent is None or _loaded_agent_did(agent) != expected_child_did:
            raise RuntimeError("Refusing to cancel retirement for an absent child")
        mandate = self.get_mandate(child_name)
        if (
            not isinstance(mandate, SpawnMandate)
            or mandate.child_did != expected_child_did
        ):
            raise RuntimeError("Refusing to cancel retirement without live authority")
        return self._spawn_authority_registry.cancel_retirement(
            child_name=child_name,
            child_did=expected_child_did,
        )

    async def _begin_destructive_spawn_retirement(
        self,
        name: str,
        *,
        known_agent_id: Optional[str],
    ) -> Optional[SpawnRetirementAdmission]:
        """Crash-order one exact hosted witness before generic offboarding.

        ``terminate_child`` has a lifecycle owner that already advances this
        state.  Administrative DELETE reaches ``remove_agent`` directly, so
        this canonical primitive must close the same restart rail itself.
        """

        async with self._lock:
            published_name, agent = self._published_agent_binding(name)
            child_did = _loaded_agent_did(agent) if agent is not None else None
            if not isinstance(child_did, str) or not child_did:
                child_did = known_agent_id
            effective_name = published_name or name
        if not isinstance(child_did, str) or not child_did:
            return None
        witness = self._spawn_authority_registry.get(child_did)
        if witness is None:
            return None
        # A retired witness is a tombstone, not live authority over any later
        # routing binding for the same identity.  In particular, it must not
        # make ordinary offboarding depend on the tombstone's historical name.
        if witness.retired:
            return SpawnRetirementAdmission(witness=witness, transitioned=False)
        if witness.child_name.casefold() != effective_name.casefold():
            raise RuntimeError(
                "Refusing destructive spawn retirement for a different routing name"
            )
        _exists, transitioned = self._spawn_authority_registry.admit_retirement(
            child_name=witness.child_name,
            child_did=witness.child_did,
        )
        return SpawnRetirementAdmission(
            witness=witness,
            transitioned=transitioned,
        )

    async def _settle_destructive_spawn_retirement(
        self,
        admission: Optional[SpawnRetirementAdmission],
    ) -> None:
        """Cancel a refused removal or finalize one whose custody is gone."""

        if admission is None or admission.witness.retired:
            return
        witness = admission.witness
        async with self._a2a_lifecycle_lock:
            async with self._lock:
                current = self._get_agent_for_lifecycle(witness.child_name)
                current_did = (
                    _loaded_agent_did(current) if current is not None else None
                )
                mandate = self.get_mandate(witness.child_name)
                exact_live_authority = (
                    current_did == witness.child_did
                    and isinstance(mandate, SpawnMandate)
                    and mandate.child_did == witness.child_did
                )
                scheduler_authority = self.scheduler_authority_for(
                    witness.child_did
                )
                exact_scheduler_authority = (
                    scheduler_authority is not None
                    and scheduler_authority[0].casefold()
                    == witness.child_name.casefold()
                )
                if exact_live_authority or exact_scheduler_authority:
                    if admission.transitioned:
                        self._spawn_authority_registry.cancel_retirement(
                            child_name=witness.child_name,
                            child_did=witness.child_did,
                        )
                    return
                # A different same-name identity or deferred cleanup still owns
                # this slot. Keep the crash-ordered denial instead of retiring
                # across ambiguous live state.
                if current is not None:
                    return
                self._spawn_authority_registry.retire(
                    child_name=witness.child_name,
                    child_did=witness.child_did,
                )
                if mandate is not None:
                    return
                self.record_expired_spawn_retirement(
                    witness.child_name,
                    expected_child_did=witness.child_did,
                    data_dir=witness.config.resolve_data_dir(self._base_data_dir),
                )

    @staticmethod
    def _fsync_spawn_retirement_directory(directory: Path) -> None:
        """Make creation of a retirement marker durable on POSIX hosts."""

        if os.name == "nt":  # pragma: no cover - directory fsync is POSIX-only
            return
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        descriptor = os.open(directory, flags)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _record_loaded_spawn_expiry(
        self,
        name: str,
        agent: KestrelAgent,
        config: LocalAgentConfig,
    ) -> None:
        """Retire one cleaned-up restored child after post-boot expiry."""

        agent_id = _loaded_agent_did(agent)
        if not isinstance(agent_id, str) or not agent_id:
            raise RuntimeError("Expired spawned candidate has no stable identity")
        self.record_expired_spawn_retirement(
            name,
            expected_child_did=agent_id,
            data_dir=config.resolve_data_dir(self._base_data_dir),
        )

    def _ensure_spawn_lifecycle(self):
        """Return the manager-owned lifecycle used by cold and live spawns.

        Cold authority restoration is a startup responsibility. It cannot
        wait for a later SpawnFeature tool call, because an expired child may
        otherwise remain routable forever on a host that never invokes that
        feature. Construction is synchronous and idempotent; TTL tasks arm
        when the signed receipt is adopted inside the running startup loop.
        """

        from kestrel_sovereign.spawn.lifecycle import SpawnedAgentLifecycle

        lifecycle = getattr(self, "_lifecycle", None)
        if not isinstance(lifecycle, SpawnedAgentLifecycle):
            lifecycle = SpawnedAgentLifecycle(self)
            self._lifecycle = lifecycle
        return lifecycle

    def _refuse_unrestored_delegated_budget(
        self, name: str, agent: KestrelAgent
    ) -> None:
        """Fail closed before publishing a cold child without budget custody.

        The live spawn path owns the hold from inception through governance
        commit. A cold load currently has no async provider reconciliation
        seam at this synchronous publication boundary, so accepting a positive
        persisted allocation would give the child its ordinary wallet and
        silently discard the signed spend ceiling. Refuse that load until a
        durable delegated-wallet restoration protocol is implemented.
        """

        mandate = vars(agent).get("_persisted_spawn_mandate")
        if not isinstance(mandate, SpawnMandate):
            return
        try:
            budget = Decimal(str(mandate.budget_allocation))
        except (ArithmeticError, TypeError, ValueError):
            raise RuntimeError("Persisted spawn budget is invalid") from None
        if not budget.is_finite() or budget <= 0:
            return

        admission = self._agent_operations.get(self._canonical_agent_name(name))
        live_spawn_owns_custody = (
            admission is not None
            and admission.kind in {"spawn", "direct-spawn-test"}
            and not admission.committed
        )
        if not live_spawn_owns_custody:
            raise RuntimeError(
                "Refusing to publish a cold budgeted child before delegated "
                "wallet custody is durably restored"
            )

    def _restore_all_verifiable_spawn_authority(self) -> None:
        """Reconcile signed child receipts after either load order."""

        for child_name, child in tuple(self._agents.items()):
            child_id = _loaded_agent_did(child)
            if child_id is None:
                continue
            existing = self._child_mandates.get(child_name)
            if existing is not None:
                # This projection was signature-verified when the child was
                # published. A supported non-cascading parent withdrawal may
                # leave that child running; unrelated registrations must not
                # reopen its proof against a parent that is intentionally no
                # longer loaded. Still refuse a corrupted name/DID binding.
                if existing.child_did != child_id:
                    raise RuntimeError(
                        f"Agent {child_name!r} has conflicting persisted spawn "
                        "authority"
                    )
                continue
            self._restore_persisted_spawn_authority(
                child_name,
                child,
                child_id,
            )

    def _registration_order_for_initialized_agents(self, items):
        """Return a stable parent-before-child order for one startup batch.

        Initialization remains fully concurrent. Only publication is ordered,
        using the signed receipt's parent DID as a dependency when that parent
        is another successfully initialized member of this same batch.
        Unknown parents stay in their original relative order and fail closed
        at ``_register_agent``; cycles likewise reach the verifier rather than
        being guessed into a relationship.
        """

        batch_dids = {
            bound_did
            for *_prefix, agent in items
            for bound_did in _loaded_agent_bound_dids(agent)
        }
        emitted_dids = {
            bound_did
            for agent in self._agents.values()
            for bound_did in _loaded_agent_bound_dids(agent)
        }
        pending = list(items)
        ordered = []
        while pending:
            progress = False
            deferred = []
            for item in pending:
                agent = item[-1]
                mandate = vars(agent).get("_persisted_spawn_mandate")
                parent_did = (
                    mandate.parent_did
                    if isinstance(mandate, SpawnMandate)
                    and mandate.parent_signature
                    else None
                )
                if (
                    parent_did is not None
                    and parent_did in batch_dids
                    and parent_did not in emitted_dids
                ):
                    deferred.append(item)
                    continue
                ordered.append(item)
                emitted_dids.update(_loaded_agent_bound_dids(agent))
                progress = True
            if not progress:
                ordered.extend(deferred)
                break
            pending = deferred
        return ordered

    def _withdraw_restored_spawn_authority(
        self, name: str, agent_id: Optional[str]
    ) -> None:
        """Roll back authority projected by a registration that did not commit."""

        mandate = self._child_mandates.get(name)
        if mandate is None or mandate.child_did != agent_id:
            return
        from kestrel_sovereign.spawn.lifecycle import SpawnedAgentLifecycle

        admission = self._agent_operations.get(
            self._canonical_agent_name(name)
        )
        lifecycle = getattr(self, "_lifecycle", None)
        if isinstance(lifecycle, SpawnedAgentLifecycle):
            witness = (
                self._spawn_authority_registry.get(agent_id)
                if isinstance(agent_id, str)
                else None
            )
            live_spawn_rollback = (
                admission is not None
                and admission.kind in {"spawn", "direct-spawn-test"}
                and not admission.committed
            )
            preserve_ttl_owner = (
                witness is not None
                and witness.active
                and witness.child_name.casefold() == name.casefold()
                and witness.mandate.ttl_seconds > 0
                and not live_spawn_rollback
            )
            lifecycle.withdraw_persisted_child(
                name,
                expected_child_did=agent_id,
                preserve_ttl_owner=preserve_ttl_owner,
            )
        parent_ids = [
            parent_did
            for parent_did, children in self._parent_children.items()
            if name in children
        ]
        if len(parent_ids) > 1:
            raise RuntimeError(
                f"Agent {name!r} is attached to multiple parent identities"
            )
        parent_did = parent_ids[0] if parent_ids else mandate.parent_did
        self._prune_child_relationship_and_mandate(parent_did, name)
        if (
            admission is not None
            and admission.provisional_spawn_authority
            and (
                admission.child is None
                or _loaded_agent_did(admission.child) == agent_id
            )
        ):
            admission.provisional_spawn_authority = False

    def _register_agent(
        self,
        name: str,
        agent: KestrelAgent,
        *,
        arm_restored_ttl: bool = True,
    ) -> None:
        """Publish one fully initialized agent to the co-hosted fleet."""
        if self._hold_store is not None:
            agent._hold_store = self._hold_store
        agent_id = _loaded_agent_did(agent)
        if not isinstance(agent_id, str) or not agent_id:
            raise RuntimeError(
                f"Cannot publish agent {name!r} without a concrete agent DID"
            )
        # The operation admission normally proves these are absent.  Keep the
        # publication seam defensive too: callers/tests may construct manager
        # state directly, and routing must never overwrite a different live
        # name or reverse DID binding.
        existing_name = next(
            (
                routing_name
                for routing_name in self._agents
                if routing_name.casefold() == name.casefold()
            ),
            None,
        )
        if existing_name is not None and self._agents[existing_name] is not agent:
            raise ValueError(f"Agent '{name}' already exists")
        bound_name = self._agent_names.get(agent_id)
        if bound_name is not None and bound_name != name:
            raise RuntimeError(
                "Cannot publish an agent DID already routed under a different "
                f"name: {agent_id!r} -> {bound_name!r}"
            )
        prepared = self._prepared_agent_names.get(agent_id)
        if prepared is not None and prepared != (name, agent):
            raise RuntimeError(
                "Cannot publish an agent DID prepared by another registration: "
                f"{agent_id!r}"
            )
        attached_manager = vars(agent).get("_agent_manager")
        if attached_manager is not None and attached_manager is not self:
            raise RuntimeError("Cannot publish an agent attached to another manager")
        # Registration is the final routing publication seam, and not every
        # caller comes through hosted initialization (the standalone Spawn
        # feature is one intentional example). Recheck the independent host
        # witness here so no alternate registrar can turn a missing local
        # receipt into root authority.
        self._verify_agent_authority(name, agent)
        was_published = self._agents.get(name) is agent
        parent_children_before = {
            parent: list(children)
            for parent, children in self._parent_children.items()
        }
        child_mandates_before = dict(self._child_mandates)

        # Construction snapshots host context before ``initialize()``.  Host
        # feature publication can finish while a cold agent is still starting,
        # after the manager's fan-out has already walked ``_agents``.  The turn
        # barrier handles cognition during that window; rebind again at this
        # final admission seam so the agent cannot become routable with a stale
        # snapshot.  Validate before adding either routing entry: a namespace
        # collision must reject onboarding without making the agent briefly
        # addressable.
        registry = self._host_context_clause_registry
        validate_registry = getattr(
            agent, "validate_host_context_clause_registry", None
        )
        bind_registry = getattr(agent, "bind_host_context_clause_registry", None)
        if registry is not None and (
            not callable(validate_registry) or not callable(bind_registry)
        ):
            raise RuntimeError(
                f"Cannot publish agent {name!r} without host context registry support"
            )
        if callable(validate_registry) and callable(bind_registry):
            validate_registry(registry)
            bind_registry(registry)

        # Cold initialization may straddle host replacement. Rebind the
        # original live service registry before this exact agent is routable.
        services = self._host_service_resolver
        validate_services = getattr(agent, "validate_host_service_resolver", None)
        bind_services = getattr(agent, "bind_host_service_resolver", None)
        if services is not None and (not callable(validate_services) or not callable(bind_services)):
            raise RuntimeError("agent cannot bind the original host services")
        if callable(validate_services) and callable(bind_services):
            validate_services(services)
            bind_services(services)

        # Refresh every shared publication pointer before the agent becomes
        # routable.  This also records that the direct rebind above consumed the
        # current generation, avoiding redundant work on its first normal turn.
        agent._host_context_publication_gate = self._host_context_publication_gate
        agent._mcp_oauth_host_policy = self._mcp_oauth_host_policy
        agent._host_context_publication_state = self._host_context_publication_state
        agent._host_context_publication_generation = (
            self._host_context_publication_state.generation
        )
        self._agents[name] = agent
        self._agent_names[agent_id] = name
        try:
            self._restore_persisted_spawn_authority(name, agent, agent_id)
            self._restore_all_verifiable_spawn_authority()
        except BaseException:
            from kestrel_sovereign.spawn.lifecycle import SpawnedAgentLifecycle

            lifecycle = getattr(self, "_lifecycle", None)
            if isinstance(lifecycle, SpawnedAgentLifecycle):
                for restored_name in set(self._child_mandates).difference(
                    child_mandates_before
                ):
                    lifecycle.withdraw_persisted_child(restored_name)
            self._parent_children.clear()
            self._parent_children.update(parent_children_before)
            self._child_mandates.clear()
            self._child_mandates.update(child_mandates_before)
            if not was_published:
                self._agents.pop(name, None)
                if self._agent_names.get(agent_id) == name:
                    self._agent_names.pop(agent_id, None)
            raise
        # SpawnFeature is agent-owned and has no request/app-state context.
        # Give every hosted agent the same manager that published it so its
        # control tools cannot silently manufacture a lineage-empty lightweight
        # manager after restart.
        agent._agent_manager = self
        if self._prepared_agent_names.get(agent_id) == (name, agent):
            self._prepared_agent_names.pop(agent_id, None)
        # Publish the registered routing key as the human display name so the
        # observability emitter (and any other consumer) attributes events to
        # the real agent name instead of falling back to "unknown" (#2461).
        # This is the authoritative override: ``KestrelAgent.__init__`` and
        # ``initialize()`` already stamp progressively better floors (#2602), and
        # ``_set_display_name`` also mirrors the name onto the owning LLMService
        # so LLM-call spans carry ``kestrel.agent_name`` (#2573). Guarded via
        # ``getattr`` because a few unit-test doubles stand in for a real agent.
        setter = getattr(agent, "_set_display_name", None)
        if callable(setter):
            setter(name)
        else:
            agent.agent_name = name
        if arm_restored_ttl:
            try:
                self._commit_restored_child_ttl(name, agent)
            except BaseException:
                self._withdraw_initialized_agent(name, agent)
                raise
        publication = vars(agent).get("_native_a2a_publication")
        if publication is not None:
            from kestrel_sovereign.a2a.native_publication import (
                NativeA2APublication,
            )

            try:
                if not isinstance(publication, NativeA2APublication):
                    raise TypeError("Native publication must be owned by the host")
                publication.publish()
            except BaseException:
                self._withdraw_initialized_agent(name, agent)
                raise
        mcp = vars(agent).get("_native_mcp_publication")
        if mcp is not None:
            from kestrel_sovereign.mcp_server.publication import NativeMCPPublication

            try:
                if not isinstance(mcp, NativeMCPPublication) or mcp.agent is not agent:
                    raise TypeError("Native MCP publication must be owned by the host")
                mcp.publish()
            except BaseException:
                self._withdraw_initialized_agent(name, agent)
                raise
        # Fleet-idleness (#F235): give EVERY agent — including ones created or
        # spawned after startup — a live view of all co-hosted agents, so
        # RestartCoordinator can gate a whole-host restart on the whole fleet
        # being idle. Installed here at the single registration point so a
        # dynamically-added agent can never bypass the gate. Resolves live, so
        # each agent sees agents registered after it.
        agent._cohosted_agents_provider = lambda: list(self._agents.values())
        if self._initializing_agents.get(name) is agent:
            self._initializing_agents.pop(name, None)
        agent._agent_manager_published = True
        publication_event = vars(agent).get("_agent_manager_publication_event")
        if isinstance(publication_event, asyncio.Event):
            publication_event.set()
        logger.info(f"Loaded agent '{name}' (DID: {agent.agent_id[:30]}...)")

    @staticmethod
    def _canonical_agent_name(name: str) -> str:
        """Return the sole identity used for case-insensitive name admission."""

        return name.casefold()

    def _published_agent_binding(
        self,
        name: str,
    ) -> tuple[Optional[str], Optional[KestrelAgent]]:
        """Resolve one case-insensitive routing name to its exact publication.

        Name admission forbids canonical duplicates, but removal is a security
        boundary and must not silently choose if internal state is corrupt.
        Returning the exact dictionary key ensures shutdown, reverse-map
        withdrawal, scheduler revocation, and runtime deletion all describe
        the same live agent even when an API/config spelling differs by case.
        """

        exact = self._agents.get(name)
        if exact is not None:
            return name, exact
        canonical = self._canonical_agent_name(name)
        matches = [
            (routing_name, agent)
            for routing_name, agent in self._agents.items()
            if self._canonical_agent_name(routing_name) == canonical
        ]
        if len(matches) > 1:
            raise RuntimeError(
                "Case-insensitive agent routing state is ambiguous; removal refused"
            )
        return matches[0] if matches else (None, None)

    def _scheduler_authority_binding_by_name(
        self,
        name: str,
    ) -> tuple[Optional[str], Optional[str]]:
        """Resolve one canonical routing name to exact scheduler authority."""

        canonical = self._canonical_agent_name(name)
        matches = [
            (routing_name, agent_id)
            for agent_id, (routing_name, _config) in self._scheduler_authority_by_did.items()
            if self._canonical_agent_name(routing_name) == canonical
        ]
        if len(matches) > 1:
            raise RuntimeError(
                "Case-insensitive scheduler authority is ambiguous; removal refused"
            )
        return matches[0] if matches else (None, None)

    def _quarantined_cleanup_name_is_reserved(self, canonical_name: str) -> bool:
        """Whether active or unsafe quarantined cleanup owns this name.

        A completed *successful* reaper is only operational history.  A
        failed/cancelled reaper is different: its storage and, for delegated
        children, its hold can require a later explicit remediation.  Keep the
        exact case-insensitive routing identity unavailable until that unsafe
        outcome is acknowledged.  If bounded history has evicted any unsafe
        record, the aggregate overflow reservation blocks every name until its
        explicit acknowledgement rather than retaining an unbounded name set.
        """

        retained_name_key = _bounded_shutdown_metadata(canonical_name)
        return (
            self._active_quarantined_cleanup_name_is_reserved(canonical_name)
            or any(
                record.canonical_agent_name == retained_name_key
                for record in self._unsafe_quarantined_shutdown_failures.values()
            )
            or self._unsafe_quarantined_shutdown_failure_overflow_reserved
        )

    def _active_quarantined_cleanup_name_is_reserved(
        self, canonical_name: str
    ) -> bool:
        """Whether a live quarantine owner is already cleaning this name."""

        retained_name_key = _bounded_shutdown_metadata(canonical_name)
        return any(
            record.canonical_agent_name == retained_name_key
            for record in self._quarantined_shutdown_reapers.values()
        )

    def _retained_child_tracking_name_is_reserved(
        self, canonical_name: str
    ) -> bool:
        """Whether an unpruned mandate or parent edge still owns this name."""

        return any(
            self._canonical_agent_name(child_name) == canonical_name
            for child_name in self._child_mandates
        ) or any(
            self._canonical_agent_name(child_name) == canonical_name
            for children in self._parent_children.values()
            for child_name in children
        )

    async def _admit_agent_operation(
        self, name: str, *, kind: str
    ) -> tuple[AgentOperationAdmission, bool]:
        """Reserve ``name`` through one operation's publish/rollback boundary.

        The returned boolean says whether this caller created the reservation.
        Nested create -> load calls made by the same task borrow their parent's
        admission; a second task is rejected before it can initialize or write
        inception data.  Lock order matches removal (A2A lifecycle then state)
        so the admission and shutdown epoch form one linearizable boundary.
        """

        canonical_name = self._canonical_agent_name(name)
        owner_task = asyncio.current_task()
        async with self._a2a_lifecycle_lock:
            if self._agent_registration_sealed:
                raise RuntimeError(
                    "Refusing agent registration because the manager is shutting down"
                )
            async with self._lock:
                # Re-check after the state-lock await because shutdown seals
                # without awaiting the A2A writer (to avoid drain deadlocks).
                if self._agent_registration_sealed:
                    raise RuntimeError(
                        "Refusing agent registration because the manager is shutting down"
                    )
                admitted = self._agent_operations.get(canonical_name)
                if admitted is not None:
                    if admitted.owner_task is owner_task:
                        if (
                            admitted.registration_epoch
                            != self._agent_registration_shutdown_epoch
                        ):
                            # Reopening the manager admits only work that
                            # begins after the completed shutdown.  A nested
                            # create -> load from an older operation must not
                            # treat that reopen as permission to initialize a
                            # new runtime around persisted identity data.
                            raise RuntimeError(
                                "Refusing agent registration because this operation "
                                "began before manager shutdown"
                            )
                        return admitted, False
                    raise ValueError(
                        f"Agent '{name}' is already being initialized or created"
                    )
                existing_name = next(
                    (
                        routing_name
                        for routing_name in self._agents
                        if routing_name.casefold() == canonical_name
                    ),
                    None,
                )
                if existing_name is not None:
                    raise ValueError(f"Agent '{name}' already exists")
                if (
                    kind in {"create", "spawn", "direct-spawn-test"}
                    and canonical_name in self._persistent_spawn_registrations
                ):
                    raise ValueError(
                        f"Agent '{name}' has a persistent spawn registration; "
                        "only its exact durable identity may be cold-loaded"
                    )
                # A failed quarantined refund restores this exact allocation so
                # an operator can retry safely.  Reusing its name for a new
                # identity before that cleanup resolves would make restoration
                # ambiguous and could attach an old hold to a new child.
                unresolved_hold_name = next(
                    (
                        child_name
                        for child_name in self._child_budgets
                        if self._canonical_agent_name(child_name) == canonical_name
                    ),
                    None,
                )
                if unresolved_hold_name is not None:
                    raise RuntimeError(
                        f"Agent '{name}' has an unresolved delegated budget cleanup"
                    )
                # A bounded DELETE may already have withdrawn this name while
                # a quarantined reaper owns its storage or a fenced delegated
                # refund.  The hold is temporarily absent while that reaper
                # runs, so ``_child_budgets`` alone has a gap in which a new
                # same-name create could race a failed refund restoration.
                # Keep the routing name unavailable until the exact reaper
                # settles; on failure the restored hold then continues the
                # reservation until an explicit safe retry succeeds.
                if self._quarantined_cleanup_name_is_reserved(canonical_name):
                    raise RuntimeError(
                        f"Agent '{name}' has unresolved quarantined cleanup"
                    )
                # Its databases must not reopen while a worker an overrunning
                # close left running may still hold them (#4328).
                if self._releases().reserves(canonical_name):
                    raise RuntimeError(
                        f"Agent '{name}' is stopped, but its resources are not "
                        "yet released: its storage is still retiring"
                    )
                # Successful quarantine retires its task record before the
                # terminal drain reconciles the deliberately retained parent
                # edge and mandate.  Keep that tracking authoritative during
                # the callback-to-reconciliation gap so a new same-name child
                # cannot inherit the old relationship.
                if self._retained_child_tracking_name_is_reserved(canonical_name):
                    raise RuntimeError(
                        f"Agent '{name}' has retained child lifecycle tracking"
                    )
                pending_spawn = self._spawn_authority_registry.pending_for_slot(
                    child_name=name,
                    config=None,
                )
                if pending_spawn is not None:
                    raise RuntimeError(
                        f"Agent '{name}' has unresolved pending spawn authority"
                    )
                admission = AgentOperationAdmission(
                    name=name,
                    canonical_name=canonical_name,
                    kind=kind,
                    registration_epoch=self._agent_registration_shutdown_epoch,
                    owner_task=owner_task,
                    agent_id_resolution_event=asyncio.Event(),
                    candidate_staged_event=asyncio.Event(),
                )
                self._agent_operations[canonical_name] = admission
                return admission, True

    async def _release_agent_operation(
        self, admission: AgentOperationAdmission
    ) -> None:
        """Release an operation's name only after its owner reached a terminal state.

        This is itself a terminal ownership handoff.  A cancelled caller can
        otherwise be interrupted while waiting for the state lock and strand a
        completed admission forever.  Keep an owned
        release task and join it through the common lifecycle contract.
        """

        async def release() -> None:
            # Operation admission is state-only after its owner reaches a
            # terminal result.  Do not reacquire the A2A writer here: callers
            # may already be waiting for an admission that is blocked behind a
            # writer they deliberately hold (for example, cancellation while
            # publication is queued).  Taking it again would turn that normal
            # ownership handoff into a re-entrancy deadlock.
            async with self._lock:
                child = admission.child
                cleanup = vars(child).get("_unpublished_cleanup_owner") if child is not None else None
                if cleanup is not None and cleanup.failure is not None:
                    # Settlement of a failed Task is not physical retirement
                    # of its resource, nor permission to reuse its name.
                    raise cleanup.failure
                slot = vars(admission).get("_spawn_slot_retirement_owner")
                if slot is not None and slot.failure is not None:
                    raise slot.failure
                rollback = vars(admission).get("_before_publish_rollback_owner")
                if rollback is not None and rollback.failure is not None:
                    raise rollback.failure
                if (
                    self._agent_operations.get(admission.canonical_name)
                    is admission
                ):
                    self._agent_operations.pop(admission.canonical_name, None)
                if admission.agent_id_resolution_event is not None:
                    admission.agent_id_resolution_event.set()
                if admission.candidate_staged_event is not None:
                    admission.candidate_staged_event.set()

        owner = vars(admission).get("_release_owner")
        if owner is None:
            owner = _OwnedLifecycleOperation(
                release, phase="agent_operation_release", resource=admission,
            )
            admission._release_owner = owner
        _cancelled, failure = await owner.join(admission.canonical_name)
        if failure is not None:
            raise failure

    async def _settle_owned_lifecycle_tasks(
        self,
        tasks: list["asyncio.Future[object]"],
        *,
        description: str,
    ) -> bool:
        """Join every owned task before reporting cancellation or failures.

        A caller's cancellation must not make a later owner invisible merely
        because an earlier join observed it first.  Each task is independently
        cancellation-safe, and this collector preserves that same terminal
        boundary for a group of related lifecycle owners.  Cancellation wins
        only after all work has settled; otherwise every terminal failure is
        retained in one group rather than dropping failures after the first.
        """

        cancelled = False
        failures: list[BaseException] = []
        originals, withdrawals = [], []
        for task in tasks:
            try:
                task_cancelled, failure = await await_lifecycle_task_completion(task, withdrawals=withdrawals)
            except BaseException as error:
                task_cancelled, failure = False, error
            cancelled = cancelled or task_cancelled
            originals.append(failure)
            if failure is None:
                continue
            if isinstance(failure, asyncio.CancelledError):
                cancelled = True
            else:
                failures.append(failure)
        control = execution_finite_error(*originals, *withdrawals)
        if control is not None and is_execution_control_error(control):
            raise control
        if cancelled:
            return True
        if failures:
            raise BaseExceptionGroup(description, failures)
        return False

    async def _release_agent_operations(
        self, admissions: list[AgentOperationAdmission]
    ) -> BaseException | None:
        """Retire every admission before returning any observed cancellation."""

        # Each operation already has one retained release owner. Admitting a
        # second fanout wrapper adds a failure boundary but owns no resource.
        failures, withdrawals = [], []
        for admission in admissions:
            try:
                await self._release_agent_operation(admission)
            except BaseException as error:
                (withdrawals if isinstance(error, asyncio.CancelledError) else failures).append(error)
        terminal = execution_finite_error(
            *failures, *withdrawals, retain_originals=True,
            isolate_control_originals=True,
        )
        if terminal is not None and (failures or is_execution_control_error(terminal)):
            raise terminal
        return terminal

    async def _retire_spawn_slot_and_admission(
        self,
        admission: AgentOperationAdmission,
        *,
        spawn_slot_admitted: bool,
    ) -> BaseException | None:
        """Retire a spawn's cap slot and name admission as one terminal tail."""

        async def retire_spawn_slot() -> None:
            if not spawn_slot_admitted or not admission.spawn_slot_active:
                return
            async with self._lock:
                if admission.spawn_slot_active:
                    self._pending_spawns -= 1
                    admission.spawn_slot_active = False
                    self._resolve_spawn_slot_terminal(admission)

        failures = []
        if spawn_slot_admitted:
            owner = vars(admission).get("_spawn_slot_retirement_owner")
            if owner is None:
                owner = _OwnedLifecycleOperation(
                    retire_spawn_slot, phase="spawn_slot_retirement", resource=admission,
                )
                admission._spawn_slot_retirement_owner = owner
            _cancelled, failure = await owner.join(admission.canonical_name)
            failures.append(failure)
        # Release the name only AFTER its exact cap slot retired. A failed
        # slot remains on the admission; this same canonical release refuses
        # reuse instead of letting a new outer fanout spend another attempt.
        try:
            await self._release_agent_operation(admission)
        except asyncio.CancelledError as error:
            failures.append(error)
        except BaseException as error:
            failures.append(error)
        terminal = execution_finite_error(
            *failures, retain_originals=True, isolate_control_originals=True,
        )
        if terminal is not None and (is_execution_control_error(terminal)
                or not isinstance(terminal, asyncio.CancelledError)):
            raise terminal
        return terminal

    def _resolve_spawn_slot_terminal(
        self,
        admission: AgentOperationAdmission,
    ) -> None:
        """Wake pending governance commits after one cap slot is terminal."""

        terminal = admission.spawn_slot_terminal
        if terminal is not None and not terminal.done():
            terminal.set_result(None)
        if terminal is not None:
            self._rejected_spawn_slot_waiters.discard(terminal)

    def _operation_is_admitted(self, admission: AgentOperationAdmission) -> bool:
        """Whether a named operation may still publish or commit state.

        The caller must hold ``_a2a_lifecycle_lock``.  Checking at publication
        rather than only before initialization closes the interval in which a
        slow load could otherwise publish just after ``shutdown_all`` finishes.
        """

        return (
            self._agent_operations.get(admission.canonical_name) is admission
            and not self._agent_registration_sealed
            and admission.registration_epoch == self._agent_registration_shutdown_epoch
        )

    def _seal_agent_registration_for_shutdown_all(self) -> None:
        """Fence publications that overlap the current fleet shutdown."""

        # Publishing is serialized by ``_a2a_lifecycle_lock``, but a normal
        # removal deliberately holds that writer while joining an ordinary
        # refund.  Waiting for it here would deadlock the terminal drain that
        # must join the same refund.  This state transition itself has no
        # await point, so it is atomic on the manager's event loop; each
        # publisher still verifies it while holding the A2A lifecycle writer.
        if not self._agent_registration_sealed:
            self._agent_registration_sealed = True
            self._agent_registration_shutdown_epoch += 1

    def _reopen_agent_registration_after_shutdown_all(self) -> None:
        """Allow registrations that begin only after the fleet sweep returns."""

        # This runs without an await point immediately before the caller
        # releases the terminal-drain lock and returns.  A task that began
        # before the sweep still has the previous epoch and remains fenced;
        # one that begins afterward observes the new epoch normally.
        self._agent_registration_sealed = False

    async def load_agent(
        self,
        name: str,
        config: LocalAgentConfig,
        *,
        expected_agent_id: Optional[str] = None,
        scheduler_lifecycle_lock_held: bool = False,
    ) -> KestrelAgent:
        """Create, initialize, and register one agent.

        This is the dynamic/single-agent loading path. Fleet startup uses the
        same initializer and registrar but batches the independent initialization
        awaits in :meth:`load_from_config`.  ``expected_agent_id`` is the
        host-scheduler authorization boundary for a cold wake: verify it before
        publishing the agent to routing so a stale/misconfigured local identity
        cannot execute a schedule claimed for another tenant.
        """
        if expected_agent_id is not None and not scheduler_lifecycle_lock_held:
            # Direct callers receive the same cold-initialization serialization
            # as the hosted scheduler. The executor passes ``True`` only while
            # it owns this exact manager-managed lifecycle writer.
            async with self.scheduler_lifecycle_lock(expected_agent_id):
                return await self.load_agent(
                    name,
                    config,
                    expected_agent_id=expected_agent_id,
                    scheduler_lifecycle_lock_held=True,
                )

        if expected_agent_id is not None:
            authority = self.scheduler_authority_for(expected_agent_id)
            if authority is None:
                raise LookupError(
                    "Refusing hosted scheduler cold wake for an agent that is "
                    "no longer authorized by the live host desired state"
                )
            authorized_name, authorized_config = authority
            if authorized_name != name or authorized_config != config:
                raise RuntimeError(
                    "Refusing hosted scheduler cold wake: the live host "
                    "authority does not match the claimed configuration"
                )
            existing = self._agents.get(name)
            if existing is not None:
                existing_did = _loaded_agent_did(existing)
                if existing_did != expected_agent_id:
                    raise RuntimeError(
                        "Refusing hosted scheduler cold wake: configured agent "
                        f"{name!r} is already loaded as {existing_did!r}, not "
                        f"the claimed DID {expected_agent_id!r}"
                    )
                return existing
            await self._load_scheduler_cold_authority_ancestors(
                expected_agent_id,
                name,
            )
        admission, owns_admission = await self._admit_agent_operation(
            name, kind="load"
        )
        admission.spawn_candidate_config = config.model_copy(deep=True)
        try:
            # Live descendant spawns borrow the outer spawn admission.  Re-read
            # the spawned parent's durable authority immediately before any
            # child object, feature initializer, or worker can start.  The
            # governance-commit check in ``_do_spawn`` remains necessary after
            # inception/provider I/O; this earlier gate prevents already-revoked
            # authority from getting a side-effecting initialization window.
            await self._verify_live_spawn_parent_before_child_start(admission)
            agent = await self._initialize_agent(
                name,
                config,
                scheduler_lifecycle_lock_held=scheduler_lifecycle_lock_held,
            )
            actual_agent_id = _loaded_agent_did(agent)
            if (
                expected_agent_id is not None
                and actual_agent_id != expected_agent_id
            ):
                cleanup_cancelled = (
                    await self._discard_unpublished_initialized_agents(
                        [(name, agent)]
                    )
                )
                if cleanup_cancelled:
                    raise asyncio.CancelledError()
                raise RuntimeError(
                    "Refusing hosted scheduler cold wake: initialized agent DID "
                    f"{actual_agent_id!r} does not match claimed DID "
                    f"{expected_agent_id!r}"
                )
            admission_deadline = self._spawn_admission_deadline(agent)
            committed = False
            withdrawn_after_onboarding_failure = False
            try:
                # Parent publication is an admission wait, not post-initialize
                # dead space. If the staged parent withdraws, this candidate is
                # still owned by the cleanup path below.
                await self._await_initializing_parent_publication(name, agent)
                if admission.before_publish is not None:
                    await self._await_before_spawn_admission_deadline(
                        lambda: admission.before_publish(agent),
                        deadline=admission_deadline,
                        phase="prepublication authority",
                        agent=agent,
                    )
                    # A live spawn signs and restamps its mandate inside the
                    # prepublication callback. The unsigned proposal above has
                    # no enforceable deadline; use the final signed timestamp
                    # for every wake-capable await that follows it.
                    admission_deadline = self._spawn_admission_deadline(agent)
                async with self._a2a_writer_before_spawn_admission_deadline(
                    deadline=admission_deadline,
                    phase="authority preparation",
                    agent=agent,
                ):
                    if not self._operation_is_admitted(admission):
                        raise RuntimeError(
                            "Refusing agent readiness because the manager is shutting down"
                        )
                    async with self._lock:
                        self._prepare_agent_authority(name, agent)
                async with self._a2a_writer_before_spawn_admission_deadline(
                    deadline=admission_deadline,
                    phase="registration publication",
                    agent=agent,
                ):
                    if not self._operation_is_admitted(admission):
                        raise RuntimeError(
                            "Refusing agent registration because the manager is shutting down"
                        )
                    await self._validate_durable_loaded_spawn_ancestors_under_lease(
                        name,
                        agent,
                    )
                    try:
                        # Host integration remains private and is bounded by
                        # the signed lifetime.  Arm that exact remaining TTL
                        # before the no-await routing publication commit.
                        self._onboarding_agents[name] = agent
                        await self._run_host_onboarding_before_mandate_expiry(
                            name,
                            agent,
                            deadline=admission_deadline,
                        )
                        self._require_spawn_admission_time(
                            admission_deadline,
                            phase="routing publication",
                            agent=agent,
                        )
                        self._commit_restored_child_ttl(name, agent)
                        self._register_agent(
                            name,
                            agent,
                            arm_restored_ttl=False,
                        )
                        self._remember_persistent_spawn_config(
                            name,
                            actual_agent_id,
                            config,
                        )
                        self._onboarding_agents.pop(name, None)
                        self._commit_dynamic_scheduler_registration(agent)
                    except BaseException as registration_failure:
                        # The registration hook can install hosted A2A policy
                        # and app routes before it reports failure.  Withdraw
                        # that partial publication *while this same writer is
                        # still held*, then perform the potentially slow agent
                        # shutdown below.  Releasing the writer first lets an
                        # inbound reader observe a rejected recipient or lets a
                        # DELETE claim a second shutdown owner.
                        rollback_cancelled, rollback_failure = (
                            await self._rollback_host_onboarding(name, agent)
                        )
                        self._withdraw_initialized_agent(name, agent)
                        withdrawn_after_onboarding_failure = True
                        if rollback_failure is not None:
                            _raise_lifecycle_outcomes(
                                "Agent onboarding and serialized rollback failed",
                                [registration_failure, rollback_failure],
                            )
                        if rollback_cancelled:
                            raise execution_finite_error(registration_failure, asyncio.CancelledError())
                        raise
                    committed = True
                    admission.published = True
                await self._finish_published_agent_readiness(
                    name,
                    agent,
                    admission,
                    deadline=admission_deadline,
                    failure_description=(
                        "Agent readiness and its published rollback failed"
                    ),
                    scheduler_lifecycle_lock_held=(
                        scheduler_lifecycle_lock_held
                    ),
                )
                self._commit_host_onboarding(agent)
                return agent
            except BaseException as onboarding_failure:
                if not committed:
                    rollback_cancelled = False
                    rollback_failure: BaseException | None = None
                    if admission.before_publish_rollback is not None:
                        owner = vars(admission).get("_before_publish_rollback_owner")
                        if owner is None:
                            owner = _OwnedLifecycleOperation(
                                lambda rollback=admission.before_publish_rollback, candidate=agent: rollback(candidate),
                                phase="agent_before_publish_rollback", resource=admission,
                            )
                            admission._before_publish_rollback_owner = owner
                        # Retain the actual private candidate before admission
                        # can fail. Terminal Task status is not permission to
                        # release a name whose signed rollback never retired.
                        admission.child = agent
                        rollback_cancelled, rollback_failure = (
                            await owner.join(name)
                        )
                    if rollback_failure is None:
                        is_uncommitted_spawn_candidate = (
                            admission.kind in {"spawn", "direct-spawn-test"}
                            and admission.child is agent
                            and not admission.committed
                        )
                        if is_uncommitted_spawn_candidate:
                            # The outer spawn owns destructive runtime cleanup.
                            # Retain this exact private candidate so its hosted
                            # namespace and credentials can still be offboarded.
                            admission.unpublished_cleanup_deferred_to_spawn = True
                            if rollback_cancelled and not _contains_lifecycle_cancellation(
                                onboarding_failure
                            ):
                                _raise_lifecycle_outcomes(
                                    "Agent onboarding failed while prepublication "
                                    "rollback observed cancellation",
                                    [
                                        onboarding_failure,
                                        asyncio.CancelledError(),
                                    ],
                                )
                        else:
                            try:
                                cleanup_cancelled = (
                                    await self._discard_unpublished_initialized_agents(
                                        [(name, agent)],
                                        already_withdrawn=(
                                            withdrawn_after_onboarding_failure
                                        ),
                                    )
                                )
                            except BaseException as cleanup_failure:
                                raise execution_finite_error(
                                    onboarding_failure, cleanup_failure,
                                    retain_originals=True, isolate_control_originals=True,
                                )
                            if cleanup_cancelled or rollback_cancelled:
                                raise execution_finite_error(
                                    onboarding_failure, asyncio.CancelledError(),
                                    retain_originals=True, isolate_control_originals=True,
                                )
                    else:
                        # The nested load must not close the graph underneath a
                        # signed receipt whose write outcome is ambiguous. The
                        # outer spawn still owns ``admission.child`` and will
                        # retry revocation before shutting this private child
                        # down (or hand it to observable quarantine).
                        admission.unpublished_cleanup_deferred_to_spawn = True
                        _raise_lifecycle_outcomes(
                            "Agent onboarding and prepublication rollback failed",
                            [onboarding_failure, rollback_failure],
                        )
                if (
                    admission.kind == "load"
                    and isinstance(
                        onboarding_failure,
                        PersistedSpawnMandateExpiredError,
                    )
                ):
                    self._record_loaded_spawn_expiry(name, agent, config)
                raise
        finally:
            if owns_admission:
                original_failure = sys.exc_info()[1]
                try:
                    release_cancelled = await self._release_agent_operations([admission])
                except BaseException as release_failure:
                    # Name-release refusal is independent terminal evidence;
                    # it cannot replace the opening/rollback originals which
                    # made that exact candidate unsafe to release.
                    raise execution_finite_error(
                        original_failure, release_failure, retain_originals=True,
                        isolate_control_originals=True,
                    )
                # Once the agent is fully published, returning cancellation
                # would report failure while leaving a live agent and a config
                # handoff that the caller may never persist. The admission is
                # now terminal, so retain the successful return instead.
                if release_cancelled and not admission.published:
                    raise execution_finite_error(original_failure, release_cancelled,
                        retain_originals=True, prefer_cancellation=True,
                        isolate_control_originals=True)

    def _reconcile_spawn_authority_restart_roster(
        self,
        config: MultiAgentConfig,
        *,
        authority_roots: frozenset[str] | None = None,
    ) -> MultiAgentConfig:
        """Reconcile desired startup state with durable host authority.

        The authority registry is committed before ``multi_agent.toml``. A
        crash between those writes must therefore make the registry repair the
        in-memory and durable restart roster, never omit the signed child.
        Conversely, terminal intent is committed before routing/config cleanup;
        a crash in that window must remove the exact retired identity from the
        roster instead of attempting and refusing it on every later boot.
        """

        # The registry and its spawn-cap accounting are host-global even when
        # this ProcessManager-launched root restores only its own authority
        # closure. Reap every positively ownerless, no-birth reservation before
        # applying that read scope; per-reservation producer locks preserve live
        # sibling attempts.
        pending = self._spawn_authority_registry.pending()
        self._spawn_authority_registry.reap_orphaned_pending_without_birth(
            reservation_ids=tuple(
                reservation.reservation_id for reservation in pending
            )
        )
        # Re-read after the locked liveness reconciliation.  A live producer's
        # reservation remains selected and continues to suppress startup; a
        # crashed pre-birth producer no longer consumes its name or cap slot.
        pending = self._selected_pending_spawn_authority(authority_roots)
        all_records = self._spawn_authority_registry.records()
        self._spawn_authority_registry.admit_orphaned_provisional_retirements(
            child_dids=tuple(
                witness.child_did
                for witness in all_records
                if witness.active and not witness.mandate.authority_committed
            )
        )
        all_records = self._spawn_authority_registry.records()

        # A cold ``autostart=false`` child never reaches load-time TTL
        # verification, so its host witness must advance here. The cap and
        # registry are host-global, so terminal reconciliation precedes the
        # standalone root's read scope; otherwise an offline sibling's expired
        # witness can permanently consume the shared cap. Retire the complete
        # durable descendant tree: authority cannot outlive the parent edge that
        # granted it. Existing crash-ordered ``retiring`` records take the same
        # recovery path, but a live in-process child prevents this startup helper
        # from stealing an active finalizer.
        terminal_roots = restart_terminal_authority_witnesses(all_records)
        records_by_parent: dict[str, list[SpawnAuthorityWitness]] = {}
        for witness in all_records:
            if witness.state != "retired":
                records_by_parent.setdefault(witness.parent_did, []).append(witness)
        terminal_dids: set[str] = set()
        for root in terminal_roots:
            tree: list[SpawnAuthorityWitness] = []
            frontier = [root]
            seen: set[str] = set()
            while frontier:
                current = frontier.pop()
                if current.child_did in seen:
                    raise RuntimeError("Host spawn authority contains a cycle")
                seen.add(current.child_did)
                tree.append(current)
                frontier.extend(records_by_parent.get(current.child_did, ()))
            if any(
                self._get_agent_for_lifecycle(witness.child_name) is not None
                for witness in tree
            ):
                continue
            terminal_dids.update(seen)
        terminal_records = tuple(
            witness
            for witness in all_records
            if witness.child_did in terminal_dids and not witness.retired
        )
        if terminal_records:
            self._spawn_authority_registry.admit_retirements(
                targets=tuple(
                    (witness.child_name, witness.child_did)
                    for witness in terminal_records
                )
            )
            by_did = {witness.child_did: witness for witness in terminal_records}
            depth: dict[str, int] = {}

            def authority_depth(witness: SpawnAuthorityWitness) -> int:
                if witness.child_did in depth:
                    return depth[witness.child_did]
                parent = by_did.get(witness.parent_did)
                value = 0 if parent is None else authority_depth(parent) + 1
                depth[witness.child_did] = value
                return value

            for witness in sorted(
                terminal_records,
                key=authority_depth,
                reverse=True,
            ):
                data_dir = witness.config.resolve_data_dir(self._base_data_dir)
                identity_db = data_dir / "kestrel_prime.db"
                identity_present = False
                try:
                    identity_db.stat()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    logger.warning(
                        "Could not inspect expired spawn witness %r; leaving its "
                        "retirement unresolved for this startup: %s",
                        witness.child_name,
                        exc,
                    )
                    continue
                else:
                    identity_present = True
                if identity_present:
                    try:
                        anchored_did = read_anchor_agent_did_sync(
                            str(data_dir),
                            mode=AgentDIDLookupMode.INSPECTION,
                        )
                    except Exception as exc:
                        # This tenant remains restart-denied by its durable
                        # ``retiring`` witness, but must not withhold unrelated
                        # healthy agents from fleet startup.
                        logger.warning(
                            "Could not inspect expired spawn witness %r; leaving "
                            "its retirement unresolved for this startup: %s",
                            witness.child_name,
                            exc,
                        )
                        continue
                    if anchored_did != witness.child_did:
                        # The old witness still expires, but an operator may
                        # have placed a legitimate replacement identity in its
                        # former slot.  Finalize only the old registry record;
                        # never stamp that replacement's database with the old
                        # child's retirement marker.
                        self._spawn_authority_registry.retire(
                            child_name=witness.child_name,
                            child_did=witness.child_did,
                        )
                        continue
                self.record_expired_spawn_retirement(
                    witness.child_name,
                    expected_child_did=witness.child_did,
                    data_dir=data_dir,
                )
        # Runtime restoration remains scoped even though terminal cleanup is a
        # host-global prerequisite. Re-read after retirement so this root never
        # adopts a sibling's child and never restores a record just finalized.
        selected_records = self._selected_spawn_authority_records(authority_roots)
        # ``promote_pending`` replaces the pending row before the producer can
        # commit governance. A sibling manager that observes that live
        # provisional interval must neither load an existing roster entry nor
        # synthesize one from the host witness. Terminal provisional rows stay
        # in ``records`` so their stale roster entries are still removed.
        provisional = tuple(
            witness
            for witness in selected_records
            if witness.active and not witness.mandate.authority_committed
        )
        records = tuple(
            witness
            for witness in selected_records
            if not (witness.active and not witness.mandate.authority_committed)
        )

        runtime_host = None
        if self._startup_config_path is not None:
            # Backend/bootstrap awaits can leave the caller's startup snapshot
            # older than an operator edit.  Durable agent policy is file-owned,
            # so apply the authority repair exactly once to a fresh snapshot.
            # The caller's host projection can contain process-local listen
            # overrides and is restored only on the returned runtime model.
            runtime_host = config.host.model_copy(deep=True)
            snapshot = self._load_startup_config(self._startup_config_path)
        else:
            snapshot = config
        reconciled, changed = repair_restart_roster(
            snapshot,
            denials=(*pending, *provisional),
            records=records,
            registry=self._spawn_authority_registry,
            base_data_dir=self._base_data_dir,
            runtime_env=self._startup_runtime_env,
        )
        if changed and self._startup_config_path is not None:
            type(reconciled).model_validate(reconciled.model_dump())
            reconciled.save(self._startup_config_path)
        if runtime_host is not None:
            reconciled = reconciled.model_copy(deep=True)
            reconciled.host = runtime_host
            type(reconciled).model_validate(reconciled.model_dump())
        return reconciled

    def _selected_spawn_authority_records(
        self,
        authority_roots: frozenset[str] | None,
    ) -> tuple[SpawnAuthorityWitness, ...]:
        """Select the durable authority records governed by this manager."""

        records = self._spawn_authority_registry.records()
        if authority_roots is not None:
            # Standalone roots launched by ProcessManager share the host
            # registry but not one in-process fleet. Select only the transitive
            # authority closure whose parent is loaded in this process; a
            # sibling root's children must remain invisible here.
            closure = set(authority_roots)
            selected: list = []
            remaining = list(records)
            while remaining:
                next_remaining = []
                advanced = False
                for witness in remaining:
                    if witness.parent_did in closure:
                        selected.append(witness)
                        closure.add(witness.child_did)
                        advanced = True
                    else:
                        next_remaining.append(witness)
                if not advanced:
                    break
                remaining = next_remaining
            return tuple(selected)
        return records

    def _selected_pending_spawn_authority(
        self,
        authority_roots: frozenset[str] | None,
    ) -> tuple[PendingSpawnAuthority, ...]:
        """Select pre-inception denials governed by this manager's roots."""

        pending = self._spawn_authority_registry.pending()
        if authority_roots is None:
            return pending
        closure = set(authority_roots)
        remaining = list(self._spawn_authority_registry.records())
        while remaining:
            next_remaining = []
            advanced = False
            for witness in remaining:
                if witness.parent_did in closure:
                    closure.add(witness.child_did)
                    advanced = True
                else:
                    next_remaining.append(witness)
            if not advanced:
                break
            remaining = next_remaining
        return tuple(
            reservation
            for reservation in pending
            if reservation.parent_did in closure
        )

    async def _required_cold_authority_names(
        self,
        config: MultiAgentConfig,
        *,
        authority_roots: frozenset[str] | None,
    ) -> frozenset[str]:
        """Find cold ancestors that this manager's active signed children need."""

        authority_records = self._selected_spawn_authority_records(authority_roots)
        loaded_dids = set(authority_roots or ())
        for loaded_agent in self._agents.values():
            loaded_dids.update(_loaded_agent_bound_dids(loaded_agent))
        return await required_cold_authority_names(
            config,
            authority_records=authority_records,
            loaded_dids=frozenset(loaded_dids),
            base_data_dir=self._base_data_dir,
        )

    def reconcile_spawn_authority_restart_roster(
        self,
        config: MultiAgentConfig,
        *,
        authority_roots: frozenset[str] | None = None,
    ) -> MultiAgentConfig:
        """Return the effective restart roster before any dependent bootstrap."""

        return self._reconcile_spawn_authority_restart_roster(
            config,
            authority_roots=authority_roots,
        )

    async def restore_spawn_authority_tree(self, root_agent: KestrelAgent) -> int:
        """Restore only descendants governed by one standalone root agent."""

        roots = _loaded_agent_bound_dids(root_agent)
        if not roots:
            raise RuntimeError("Standalone spawn restoration requires a stable root DID")
        # Restored, the root is a live creditor again (``_live_creditor``).
        self._stopped_spawn_roots = [
            stopped for stopped in self._stopped_spawn_roots
            if stopped is not root_agent
        ]
        return await self.load_from_config(
            MultiAgentConfig(agents={}),
            authority_roots=roots,
        )

    async def shutdown_spawn_authority_tree(self, root_agent: KestrelAgent) -> None:
        """Stop running descendants and retain cold authority for restart.

        Ordinary feature shutdown is a Stop, not a terminal Hold: persistent
        signed witnesses remain restartable by design.  Registry-only finite
        descendants still need an owned deadline while this process remains
        alive, even though there is no runtime for ``terminate_children`` to
        visit.

        Once its descendants are stopped the root is no longer a live
        creditor (``_live_creditor``) until ``restore_spawn_authority_tree``
        restores it: a delegated refund deferred until a descendant's storage
        lets go is then never paid into the root's closing wallet (#4328).
        """

        roots = _loaded_agent_bound_dids(root_agent)
        if not roots:
            raise RuntimeError("Standalone spawn shutdown requires a stable root DID")
        root_token = _STANDALONE_AUTHORITY_ROOTS.set((root_agent,))
        try:
            finite_witnesses = tuple(
                witness
                for witness in self._selected_spawn_authority_records(
                    frozenset(roots)
                )
                if witness.active and witness.mandate.ttl_seconds > 0
            )
            if finite_witnesses:
                lifecycle = self._ensure_spawn_lifecycle()
                for witness in finite_witnesses:
                    lifecycle.arm_cold_authority_ttl(
                        witness.child_name,
                        witness.mandate,
                        authority_parent_did=self.resolve_spawn_authority_parent_did(
                            witness.child_name,
                            witness.child_did,
                            witness.parent_did,
                        ),
                    )
            outcomes: list[BaseException] = []
            for root_did in sorted(roots):
                try:
                    await self.terminate_children(root_did, offboard_runtime=False)
                except BaseException as exc:
                    outcomes.append(exc)
            drain_withdrawals = []
            try:
                await self.drain_quarantined_shutdowns(withdrawals=drain_withdrawals)
            except BaseException as exc:
                outcomes.append(exc)
            outcomes.extend(drain_withdrawals)
            # Its descendants are stopped and the root's own shutdown goes on
            # to close its wallet: from here it is not a live creditor. A
            # refund a descendant's retiring storage deferred past this point
            # stays owed (``creditor_not_live``) rather than being paid into
            # that wallet, until the root is restored (#4328, rv-4328-3).
            if all(stopped is not root_agent for stopped in self._stopped_spawn_roots):
                self._stopped_spawn_roots.append(root_agent)
            _raise_lifecycle_outcomes(
                "Standalone spawn descendant shutdown had terminal failures",
                outcomes,
            )
        finally:
            _STANDALONE_AUTHORITY_ROOTS.reset(root_token)

    async def load_from_config(
        self,
        config: MultiAgentConfig,
        *,
        authority_roots: frozenset[str] | None = None,
        restart_roster_reconciled: bool = False,
        before_initialize: Callable[[tuple[str, ...]], None] | None = None,
    ) -> int:
        """Load all autostart agents from a MultiAgentConfig.

        Per-agent failures are recorded in ``self._init_failures`` so the
        FastAPI lifespan handler can surface them via ``/health`` (lifecycle
        hardening #377 — without this, a multi-agent host whose providers
        all failed to initialize would silently report a healthy startup).

        Args:
            config: Effective host configuration to load.
            authority_roots: Optional restart-authority roots for standalone
                or scoped restoration.
            restart_roster_reconciled: The caller already reconciled ``config``
                against durable spawn authority and has kept that exact roster
                coupled to another authorization preflight. The server uses
                this after seeding the shared scheduler protocol; ordinary
                callers leave it false so restart authority is still enforced.
            before_initialize: Called once with the names this load starts,
                in config order, before any of them is admitted or
                initialized: the ``autostart`` registrations plus any cold
                ancestor an active signed child needs, less durably retired
                children. An ``autostart=false`` registration no child needs
                is not among them. An exception it raises propagates.

        Returns:
            Number of agents successfully loaded.
        """
        if not restart_roster_reconciled:
            config = self.reconcile_spawn_authority_restart_roster(
                config,
                authority_roots=authority_roots,
            )
        # Host authority has a deadline even when its child never publishes.
        # Arm every selected finite witness before filtering autostart rows or
        # attempting provider/storage initialization; a skipped or failed load
        # must not convert a signed TTL into permanent name/cap ownership.
        finite_witnesses = tuple(
            witness
            for witness in self._selected_spawn_authority_records(authority_roots)
            if witness.active and witness.mandate.ttl_seconds > 0
        )
        if finite_witnesses:
            lifecycle = self._ensure_spawn_lifecycle()
            for witness in finite_witnesses:
                lifecycle.arm_cold_authority_ttl(
                    witness.child_name,
                    witness.mandate,
                    authority_parent_did=witness.parent_did,
                )
        required_cold_names = await self._required_cold_authority_names(
            config,
            authority_roots=authority_roots,
        )
        loaded = 0
        # Reset failure list — fresh load attempt.
        self._init_failures = []
        # RESERVE every configured port and the host's own port (codex P1
        # rounds 4-5 on #2358): a runtime-created agent must never take a port
        # something already owns — once persisted, the next boot fails
        # MultiAgentConfig's port-conflict validation and bricks startup. A
        # high host port must NOT starve the range below it (round 6).
        host_port = getattr(getattr(config, "host", None), "port", None)
        if isinstance(host_port, int):
            self._reserved_ports.add(host_port)
        for agent_cfg in config.agents.values():
            if isinstance(agent_cfg, LocalAgentConfig):
                self._reserved_ports.add(agent_cfg.port)
        pending: list[tuple[str, LocalAgentConfig]] = []
        for name, agent_cfg in startup_roster_candidates(
            config,
            required_cold_names=required_cold_names,
            base_data_dir=self._base_data_dir,
        ):
            if authority_roots is not None:
                existing_name = next(
                    (
                        published_name
                        for published_name in self._agents
                        if published_name.casefold() == name.casefold()
                    ),
                    None,
                )
                if existing_name is not None:
                    existing = self._agents[existing_name]
                    existing_did = _loaded_agent_did(existing)
                    witness = (
                        self._spawn_authority_registry.get(existing_did)
                        if isinstance(existing_did, str)
                        else None
                    )
                    if (
                        witness is not None
                        and witness.active
                        and witness.child_name.casefold() == name.casefold()
                        and self._spawn_authority_registry.same_data_slot(
                            witness.config,
                            agent_cfg,
                        )
                    ):
                        logger.info(
                            "Standalone spawn restore already has child %r loaded",
                            name,
                        )
                        continue
            pending.append((name, agent_cfg))
        if before_initialize is not None:
            before_initialize(tuple(name for name, _agent_cfg in pending))

        # Admit every configured name before running concurrent initialization.
        # Each admission is held by this batch task until the exact result has
        # either published or completed its single cleanup attempt.  That makes
        # a concurrent dynamic create/load fail before duplicate initialization.
        admitted: list[tuple[str, LocalAgentConfig, AgentOperationAdmission]] = []
        batch_failure = None
        # Finite batch caller evidence: committed per-agent loads may finish
        # readiness successfully after withdrawal, but the aggregate must
        # retain the ACTUAL C, not infer one later from cancelling() counts.
        batch_withdrawals: list[BaseException] = []
        try:
            for name, agent_cfg in pending:
                try:
                    admission, owns_admission = await self._admit_agent_operation(
                        name, kind="batch-load"
                    )
                    assert owns_admission
                    admission.spawn_candidate_config = agent_cfg.model_copy(deep=True)
                except Exception as exc:
                    logger.error("Failed to admit configured agent %r: %s", name, exc)
                    self._init_failures.append((name, exc))
                    continue
                admitted.append((name, agent_cfg, admission))

            # Agent storage, provider construction, and feature initialization
            # are independent. Run them concurrently, then register successful
            # results in config order so UI/fleet order remains stable.
            init_slots = asyncio.Semaphore(self._init_concurrency)
            stage_lock = asyncio.Lock()
            all_candidates_staged = asyncio.Event()
            stage_arrivals: set[str] = set()

            async def _stage_candidate(
                name: str,
                _agent: Optional[KestrelAgent] = None,
            ) -> None:
                """Wait until every admitted batch identity is staged or failed."""

                async with stage_lock:
                    stage_arrivals.add(self._canonical_agent_name(name))
                    if len(stage_arrivals) == len(admitted):
                        all_candidates_staged.set()
                await all_candidates_staged.wait()

            async def _bounded_initialize(name, agent_cfg, admission):
                stage_token = _BATCH_STAGE_CALLBACK.set(_stage_candidate)
                semaphore_token = _BATCH_ACTIVE_BOOT_SEMAPHORE.set(init_slots)
                try:
                    try:
                        initialized = await self._initialize_agent(name, agent_cfg)
                    except BaseException as initialization_failure:
                        # A signed sibling can already be waiting for this exact
                        # admission's immutable DID or construction boundary.
                        # Complete both before joining the batch stage barrier:
                        # the barrier itself waits for that sibling, so deferring
                        # these wakeups to the batch-wide final release deadlocks
                        # startup when this initializer failed before its anchor
                        # read or candidate construction.
                        if admission.agent_id_resolution_event is not None:
                            admission.agent_id_resolution_event.set()
                        if admission.candidate_staged_event is not None:
                            admission.candidate_staged_event.set()
                        await _stage_candidate(name)
                        if (
                            admission.host_authority_expired
                            and _contains_lifecycle_cancellation(
                                initialization_failure
                            )
                        ):
                            raise PersistedSpawnMandateExpiredError(
                                "Persisted spawn mandate expired during batch "
                                "initialization"
                            ) from initialization_failure
                        raise
                    try:
                        await _stage_candidate(name)
                    except asyncio.CancelledError as staging_failure:
                        # A lightweight/test initializer may not participate in
                        # the construction barrier itself. Once it returned a
                        # private agent, this wrapper owns that result even if
                        # cancellation lands while terminal staging unblocks.
                        try:
                            await self._discard_unpublished_initialized_agents([(name, initialized)])
                        except BaseException as cleanup_failure:
                            raise execution_finite_error(
                                staging_failure, cleanup_failure, retain_originals=True,
                                isolate_control_originals=True,
                            )
                        raise
                    return initialized
                finally:
                    _BATCH_ACTIVE_BOOT_SEMAPHORE.reset(semaphore_token)
                    _BATCH_STAGE_CALLBACK.reset(stage_token)

            init_tasks = []
            failed_admission_task = None

            async def collect_initializer_results():
                # No cancellable gathering future may forward a second
                # interrupt while an accepted initializer is unwinding.
                def interrupt_batch(_current):
                    all_candidates_staged.set()
                    for initializer in init_tasks:
                        if not initializer.done() and not initializer.cancelling():
                            initializer.cancel()
                results = []
                for initializer in init_tasks:
                    outcome = await await_owned_task(
                        initializer, cancel_on_caller_cancellation=interrupt_batch,
                    )
                    physical = owned_task_error(initializer)
                    if outcome.cancellation is not None or outcome.error is not physical:
                        raise execution_finite_error(
                            outcome.error, outcome.cancellation, retain_originals=True,
                            isolate_control_originals=True,
                        )
                    results.append(physical if physical is not None else outcome.result)
                return results

            try:
                for name, agent_cfg, admission in admitted:
                    receipt = OwnedTaskAdmission()
                    try:
                        create_owned_task(
                            _bounded_initialize(name, agent_cfg, admission),
                            name=f"agent_batch_initialize:{admission.canonical_name}",
                            retain_originals=True, admission=receipt,
                        )
                    except BaseException:
                        failed_admission_task = receipt.task
                        raise
                    finally:
                        if receipt.task is not None:
                            # Inventory acceptance even when canonical callback
                            # publication refused. Its start gate prevents an
                            # unowned initializer body, including eager Tasks.
                            admission.owner_task = receipt.task
                            init_tasks.append(receipt.task)
                results = await collect_initializer_results()
            except BaseException as initial_failure:
                # A later admission can fail before joining begins. Release the
                # construction barrier first: a cancelled native initializer
                # can itself need that barrier to finish its original unwind.
                all_candidates_staged.set()
                for initializer in init_tasks:
                    if (initializer is not failed_admission_task
                        and not initializer.done() and not initializer.cancelling()):
                        initializer.cancel()
                # Results that already initialized are invisible to shutdown_all(), so
                # this batch still owns their cleanup.  Cancellation wins only
                # after all of those ownership transfers have settled.
                # These original initializer Tasks are already owned. Recovery
                # must not depend on admitting a NEW collector before their
                # successful private results can be retired. Join each actual
                # result through repeated cancellation, preserving its carrier.
                settled = []
                for initializer in init_tasks:
                    outcome = await await_owned_task(initializer)
                    initial_failure = execution_finite_error(
                        initial_failure, outcome.error, outcome.cancellation, retain_originals=True,
                        isolate_control_originals=True)
                    physical = owned_task_error(initializer)
                    settled.append(physical if physical is not None else initializer.result())
                initialized = [
                    (name, result)
                    for (name, _, _), result in zip(admitted, settled)
                    if not isinstance(result, BaseException)
                ]
                try:
                    cleanup_cancelled = (
                        await self._discard_unpublished_initialized_agents(initialized)
                    )
                except BaseException as cleanup_failure:
                    terminal = execution_finite_error(
                        initial_failure, *(
                            result for result in settled if isinstance(result, BaseException)
                        ), cleanup_failure,
                        retain_originals=True, prefer_cancellation=True, isolate_control_originals=True,
                    )
                    raise terminal
                terminal = execution_finite_error(initial_failure, *(
                    result for result in settled if isinstance(result, BaseException)
                ), retain_originals=True, prefer_cancellation=True, isolate_control_originals=True)
                raise terminal

            fatal = next(
                (
                    result
                    for result in results
                    if isinstance(result, BaseException)
                    and (not isinstance(result, Exception) or is_execution_control_error(result))
                ),
                None,
            )
            if fatal is not None:
                initialized = [
                    (name, result)
                    for (name, _, _), result in zip(admitted, results)
                    if not isinstance(result, BaseException)
                ]
                try:
                    cleanup_cancelled = (
                        await self._discard_unpublished_initialized_agents(initialized)
                    )
                except BaseException as cleanup_failure:
                    terminal = execution_finite_error(fatal, *(
                        result for result in results if isinstance(result, BaseException)
                    ), cleanup_failure, retain_originals=True, prefer_cancellation=True, isolate_control_originals=True)
                    raise terminal
                terminal = execution_finite_error(fatal, *(
                    result for result in results if isinstance(result, BaseException)
                ), retain_originals=True, prefer_cancellation=True, isolate_control_originals=True)
                raise terminal

            unpublished = {
                name: result
                for (name, _, _), result in zip(admitted, results)
                if not isinstance(result, BaseException)
            }
            try:
                initialized_for_registration = []
                for (name, _, admission), result in zip(admitted, results):
                    if isinstance(result, BaseException):
                        e = result
                        if isinstance(e, IdentityReadinessError):
                            logger.error(
                                "Failed to load agent '%s': %s "
                                "(code=%s, cause_type=%s)",
                                name,
                                e,
                                e.error_code,
                                e.cause_type,
                            )
                        else:
                            logger.error(
                                f"Failed to load agent '{name}': {e}",
                                exc_info=(type(e), e, e.__traceback__),
                            )
                        self._init_failures.append((name, e))
                        continue
                    initialized_for_registration.append(
                        (name, admission, result)
                    )

                for name, admission, result in (
                    self._registration_order_for_initialized_agents(
                        initialized_for_registration
                    )
                ):
                    try:
                        withdrawn_after_onboarding_failure = False
                        admission_deadline = self._spawn_admission_deadline(result)
                        async with self._a2a_writer_before_spawn_admission_deadline(
                            deadline=admission_deadline,
                            phase="authority preparation",
                            agent=result,
                        ):
                            if not self._operation_is_admitted(admission):
                                raise RuntimeError(
                                    "Agent initialization completed after manager shutdown began"
                                )
                            async with self._lock:
                                self._prepare_agent_authority(name, result)
                        async with self._a2a_writer_before_spawn_admission_deadline(
                            deadline=admission_deadline,
                            phase="registration publication",
                            agent=result,
                        ):
                            if not self._operation_is_admitted(admission):
                                raise RuntimeError(
                                    "Agent initialization completed after manager shutdown began"
                                )
                            await self._validate_durable_loaded_spawn_ancestors_under_lease(
                                name,
                                result,
                            )
                            try:
                                self._onboarding_agents[name] = result
                                await self._run_host_onboarding_before_mandate_expiry(
                                    name,
                                    result,
                                    deadline=admission_deadline,
                                )
                                self._require_spawn_admission_time(
                                    admission_deadline,
                                    phase="routing publication",
                                    agent=result,
                                )
                                self._commit_restored_child_ttl(name, result)
                                self._register_agent(
                                    name,
                                    result,
                                    arm_restored_ttl=False,
                                )
                                self._remember_persistent_spawn_config(
                                    name,
                                    _loaded_agent_did(result),
                                    config.agents[name],
                                )
                                self._onboarding_agents.pop(name, None)
                                self._commit_dynamic_scheduler_registration(result)
                            except BaseException as registration_failure:
                                # Mirror the single-load path: an onboarding
                                # rejection is withdrawn before releasing the
                                # A2A writer, while cleanup remains outside the
                                # writer so it cannot block inbound topology.
                                rollback_cancelled, rollback_failure = (
                                    await self._rollback_host_onboarding(
                                        name,
                                        result,
                                    )
                                )
                                self._withdraw_initialized_agent(name, result)
                                withdrawn_after_onboarding_failure = True
                                terminal = execution_finite_error(registration_failure, rollback_failure)
                                if terminal is not None and is_execution_control_error(terminal):
                                    raise terminal
                                if rollback_failure is not None:
                                    _raise_lifecycle_outcomes(
                                        "Batch onboarding and serialized rollback failed",
                                        [registration_failure, rollback_failure],
                                    )
                                if rollback_cancelled:
                                    raise asyncio.CancelledError()
                                raise
                            admission.published = True
                        unpublished.pop(name, None)
                        await self._finish_published_agent_readiness(
                            name,
                            result,
                            admission,
                            deadline=admission_deadline,
                            failure_description=(
                                "Batch agent readiness and its published rollback failed"
                            ),
                            withdrawals=batch_withdrawals,
                        )
                        self._commit_host_onboarding(result)
                        loaded += 1
                    except BaseException as onboarding_failure:
                        # Claim before the first cleanup await.  If that cleanup
                        # fails, the outer batch handler must not discover and
                        # shut down this same initialized agent a second time.
                        claimed = unpublished.pop(name, None)
                        cleanup_failure: Optional[BaseException] = None
                        cleanup_cancelled = False
                        if claimed is not None:
                            try:
                                cleanup_cancelled = (
                                    await self._discard_unpublished_initialized_agents(
                                        [(name, claimed)],
                                        already_withdrawn=withdrawn_after_onboarding_failure,
                                    )
                                )
                            except BaseException as error:
                                cleanup_failure = error
                        terminal = execution_finite_error(
                            onboarding_failure, cleanup_failure, retain_originals=True,
                            prefer_cancellation=True, isolate_control_originals=True,
                        )
                        if terminal is not None and is_execution_control_error(terminal):
                            raise terminal
                        if (
                            isinstance(onboarding_failure, asyncio.CancelledError)
                            or cleanup_cancelled
                            or isinstance(cleanup_failure, asyncio.CancelledError)
                        ):
                            raise execution_finite_error(onboarding_failure, cleanup_failure,
                                retain_originals=True, prefer_cancellation=True,
                                isolate_control_originals=True)
                        if cleanup_failure is not None:
                            if isinstance(onboarding_failure, Exception) and isinstance(
                                cleanup_failure, Exception
                            ):
                                raise ExceptionGroup(
                                    "Agent onboarding and its claimed cleanup failed",
                                    [onboarding_failure, cleanup_failure],
                                )
                            raise cleanup_failure
                        if isinstance(
                            onboarding_failure,
                            PersistedSpawnMandateExpiredError,
                        ):
                            agent_config = config.agents[name]
                            if not isinstance(agent_config, LocalAgentConfig):
                                raise RuntimeError(
                                    "Expired local candidate has no local configuration"
                                )
                            self._record_loaded_spawn_expiry(
                                name,
                                result,
                                agent_config,
                            )
                        if not isinstance(onboarding_failure, Exception):
                            raise onboarding_failure
                        logger.error(
                            "Failed to onboard agent %r after initialization: %s",
                            name,
                            onboarding_failure,
                            exc_info=True,
                        )
                        self._init_failures.append((name, onboarding_failure))
                        continue
            except BaseException as publication_failure:
                # ``unpublished`` contains only agents this path still owns;
                # failing onboarding claimed its result before cleanup above.
                cleanup_failure: Optional[BaseException] = None
                cleanup_cancelled = False
                if unpublished:
                    claimed_unpublished = list(unpublished.items())
                    unpublished.clear()
                    try:
                        cleanup_cancelled = (
                            await self._discard_unpublished_initialized_agents(
                                claimed_unpublished
                            )
                        )
                    except BaseException as error:
                        cleanup_failure = error
                terminal = execution_finite_error(
                    publication_failure, cleanup_failure, retain_originals=True,
                    prefer_cancellation=True, isolate_control_originals=True,
                )
                if terminal is not None and is_execution_control_error(terminal):
                    raise terminal
                if (
                    isinstance(publication_failure, asyncio.CancelledError)
                    or cleanup_cancelled
                    or isinstance(cleanup_failure, asyncio.CancelledError)
                ):
                    raise execution_finite_error(publication_failure, cleanup_failure,
                        retain_originals=True, prefer_cancellation=True,
                        isolate_control_originals=True)
                if cleanup_failure is not None:
                    if isinstance(publication_failure, Exception) and isinstance(
                        cleanup_failure, Exception
                    ):
                        raise ExceptionGroup(
                            "Batch publication and claimed cleanup failed",
                            [publication_failure, cleanup_failure],
                        )
                    raise cleanup_failure
                raise
            return loaded
        except BaseException as error:
            batch_failure = error
            raise
        finally:
            # No batch admission is reusable until all initialization,
            # publication, or claimed cleanup paths above have settled.
            release_failure = None
            release_cancelled = False
            try:
                release_cancelled = await self._release_agent_operations(
                    [admission for _, _, admission in admitted]
                )
            except BaseException as error:
                release_failure = error
            terminal = execution_finite_error(
                batch_failure, release_failure, release_cancelled or None,
                *batch_withdrawals, retain_originals=True,
                prefer_cancellation=True, isolate_control_originals=True,
            )
            if terminal is not None and is_execution_control_error(terminal):
                raise terminal
            if release_failure is not None:
                raise terminal
            if release_cancelled or batch_withdrawals:
                raise terminal

    @property
    def init_failures(self) -> list[tuple[str, Exception]]:
        """Read-only view of per-agent initialization failures from the last
        ``load_from_config`` call. Used by the FastAPI lifespan to surface
        lifecycle errors (e.g. ``NoLLMProvidersError`` or an identity
        readiness failure) via ``/health``.
        """
        return list(self._init_failures)

    @property
    def cold_scheduler_identity_failures(self) -> list[tuple[str, Exception]]:
        """Unavailable configured identities omitted from scheduler routing.

        These are deliberately distinct from ``init_failures``: an autostart
        tenant may already have failed boot, and a cold tenant may be
        unincepted.  In either case the host can still route healthy peers,
        while readiness reports that this tenant's schedules are unavailable.
        """

        return list(self._cold_scheduler_identity_failures)

    def get_agent(self, name: str) -> Optional[KestrelAgent]:
        """Get an agent by name (case-insensitive)."""
        # Try exact match first
        agent = self._agents.get(name)
        if agent and not self._agent_route_is_fenced(name, agent):
            return agent
        # Try case-insensitive
        name_lower = name.lower()
        for key, agent in self._agents.items():
            if (
                key.lower() == name_lower
                and not self._agent_route_is_fenced(key, agent)
            ):
                return agent
        return None

    def _get_agent_for_lifecycle(self, name: str) -> Optional[KestrelAgent]:
        """Resolve private cleanup ownership even after public route fencing."""

        exact = self._agents.get(name)
        if exact is not None:
            return exact
        canonical_name = self._canonical_agent_name(name)
        return next(
            (
                agent
                for routing_name, agent in self._agents.items()
                if self._canonical_agent_name(routing_name) == canonical_name
            ),
            None,
        )

    def resolve_spawn_authority_parent_did(
        self,
        child_name: str,
        child_did: str,
        claimed_parent_did: str,
    ) -> str:
        """Map a verified signed parent alias to the manager's stable lineage DID."""

        if not isinstance(child_name, str) or not child_name:
            raise TypeError("spawn authority child name must be non-empty")
        if not isinstance(child_did, str) or not child_did:
            raise TypeError("spawn authority child DID must be non-empty")
        if not isinstance(claimed_parent_did, str) or not claimed_parent_did:
            raise TypeError("spawn authority parent DID must be non-empty")

        canonical_name = self._canonical_agent_name(child_name)
        projections = [
            mandate
            for name, mandate in self._child_mandates.items()
            if self._canonical_agent_name(name) == canonical_name
        ]
        if len(projections) > 1:
            raise RuntimeError("Spawn authority projection is ambiguous")
        if projections:
            mandate = projections[0]
            if (
                mandate.child_did != child_did
                or mandate.parent_did != claimed_parent_did
            ):
                raise RuntimeError("Spawn authority projection conflicts with witness")
            parents = [
                parent_did
                for parent_did, children in self._parent_children.items()
                if any(
                    self._canonical_agent_name(name) == canonical_name
                    for name in children
                )
            ]
            if len(parents) > 1:
                raise RuntimeError("Spawn authority projection has multiple parents")
            if parents:
                return parents[0]

        matches = [
            agent
            for agent in self._agents.values()
            if claimed_parent_did in _loaded_agent_bound_dids(agent)
        ]
        if len(matches) > 1:
            raise RuntimeError("Spawn authority parent identity is ambiguous")
        if matches:
            return _loaded_agent_did(matches[0]) or claimed_parent_did
        return claimed_parent_did

    def list_agents(self) -> dict[str, KestrelAgent]:
        """Return all loaded agents as {name: agent}."""
        return {
            name: agent
            for name, agent in self._agents.items()
            if not self._agent_route_is_fenced(name, agent)
        }

    def validate_host_context_clause_registry(self, registry) -> None:
        """Preflight one host registry against every currently loaded agent."""

        for agent in self._agents.values():
            agent.validate_host_context_clause_registry(registry)

    def bind_host_context_clause_registry(self, registry) -> None:
        """Publish host context to loaded, initializing, and future agents."""

        self.validate_host_context_clause_registry(registry)
        agents = tuple(self._agents.values())
        for agent in agents:
            agent.bind_host_context_clause_registry(registry)
        self._host_context_clause_registry = registry
        state = self._host_context_publication_state
        state.registry = registry
        state.generation += 1
        for agent in agents:
            agent._host_context_publication_state = state
            agent._host_context_publication_generation = state.generation

    def validate_host_service_resolver(self, resolver) -> None:
        from kestrel_sovereign.operator.host_services import HostServiceBinding
        HostServiceBinding.validate(resolver)
        for agent in self._agents.values():
            agent.validate_host_service_resolver(resolver)

    def bind_host_service_resolver(self, resolver) -> None:
        """Publish one registry to current, cold and future exact agents."""
        self.validate_host_service_resolver(resolver)
        agents = tuple(self._agents.values())
        for agent in agents:
            agent.bind_host_service_resolver(resolver)
        self._host_service_resolver = resolver
        state = self._host_context_publication_state
        state.service_resolver = resolver
        state.generation += 1
        for agent in agents:
            agent._host_context_publication_state = state
            agent._host_context_publication_generation = state.generation

    def clear_host_service_resolver(self, expected) -> bool:
        """Withdraw only this exact host generation, including cold agents."""
        if self._host_service_resolver is not expected:
            return False
        # Revoke the shared pointer before independent per-agent cleanup, so
        # one failing adapter cannot keep cold or retained discoveries current.
        self._host_service_resolver = None
        state = self._host_context_publication_state
        state.service_resolver = None
        state.generation += 1
        failures = []
        for agent in tuple(self._agents.values()):
            try:
                agent.clear_host_service_resolver(expected)
            except BaseException as error:
                failures.append(error)
        if failures:
            raise execution_finite_error(*failures, retain_originals=True)
        return True

    def set_host_context_publication_gate(self, gate: asyncio.Event) -> None:
        """Gate current and future agent turns until host policy is published."""

        self._host_context_publication_gate = gate
        for agent in self._agents.values():
            agent._host_context_publication_gate = gate
            agent._host_context_publication_state = (
                self._host_context_publication_state
            )

    async def local_agent_configs_by_did(
        self,
        config: MultiAgentConfig,
    ) -> dict[str, tuple[str, LocalAgentConfig]]:
        """Return every local configured agent keyed by its durable DID.

        Unlike :meth:`list_agents`, this includes ``autostart=false`` agents.
        A host-owned scheduler needs that complete map to wake a cold target
        after it atomically claims a due row in the shared PostgreSQL database.
        Loaded agents provide their in-memory identity. Explicitly cold
        identities use an immutable local read; autostart identities instead
        use the same read/write WAL-recovery lookup as imminent initialization.
        """
        mapping: dict[str, tuple[str, LocalAgentConfig]] = {}
        self._cold_scheduler_identity_failures = []
        for name, agent_config in config.agents.items():
            if not isinstance(agent_config, LocalAgentConfig):
                continue
            resolved_dir = agent_config.resolve_data_dir(self._base_data_dir)
            if spawn_retirement_denies_startup(resolved_dir):
                # Retirement is desired-state denial, not merely an autostart
                # preference.  A host scheduler must not reauthorize the same
                # row for a cold wake after normal startup correctly skipped it.
                continue

            agent = self._agents.get(name)
            agent_id = _loaded_agent_did(agent) if agent is not None else None
            if not isinstance(agent_id, str) or not agent_id:
                try:
                    # An autostart entry is about to open this exact local
                    # identity database during normal startup. Let shared
                    # scheduler preflight take that same recovery path, so an
                    # interrupted WAL is replayed before scheduler authority is
                    # seeded. Explicitly cold entries remain immutable-read-only
                    # until a scheduler cold wake is authorized to initialize.
                    lookup_mode = (
                        AgentDIDLookupMode.INITIALIZATION
                        if agent_config.autostart
                        else AgentDIDLookupMode.COLD_READ_ONLY
                    )
                    agent_id = await read_anchor_agent_did(
                        str(resolved_dir),
                        mode=lookup_mode,
                    )
                except Exception as exc:
                    # An autostart agent may already have failed its independent
                    # boot attempt.  Do not let a second cold-DID lookup roll
                    # back healthy PostgreSQL tenants; omit only the unresolved
                    # DID from scheduler authority and surface its failure in
                    # readiness.  This is equally important for an explicitly
                    # cold entry: neither state is safe to authorize without a
                    # durable local identity witness.
                    logger.warning(
                        "Skipping unavailable scheduler identity for agent %r: %s",
                        name,
                        exc,
                        exc_info=True,
                    )
                    self._cold_scheduler_identity_failures.append((name, exc))
                    continue

            if agent_id in mapping:
                existing_name = mapping[agent_id][0]
                raise ValueError(
                    "Local multi-agent configuration maps the same DID to "
                    f"both {existing_name!r} and {name!r}: {agent_id!r}"
                )
            mapping[agent_id] = (name, agent_config)
        self._seed_scheduler_authority(mapping)
        return mapping

    async def resolve_registered_agent_id(
        self,
        name: str,
        config: LocalAgentConfig,
        *,
        require_config_identity: bool = False,
    ) -> str:
        """Resolve a persisted local registration to one durable DID.

        Destructive offboarding calls this before mutating ``multi_agent.toml``.
        A loaded or scheduler-authorized identity is accepted only when it is
        coherent with the requested registration; an otherwise cold identity
        is read through the immutable anchor path.  Failure is intentionally a
        refusal, never permission to guess a namespace from the routing name.
        ``require_config_identity`` binds a loaded agent to its concrete live
        storage slot (which remains valid while SQLite identity is in WAL) or
        accepts the exact config already bound by scheduler authority. A cold
        registration still uses the immutable anchor path.
        """

        if not isinstance(config, LocalAgentConfig):
            raise ValueError("Registered agent is not a local hosted agent.")
        canonical_name = self._canonical_agent_name(name)
        async with self._lock:
            loaded_matches = [
                agent
                for routing_name, agent in self._agents.items()
                if self._canonical_agent_name(routing_name) == canonical_name
            ]
            authority_matches = [
                (agent_id, entry)
                for agent_id, entry in self._scheduler_authority_by_did.items()
                if self._canonical_agent_name(entry[0]) == canonical_name
            ]
        if len(loaded_matches) > 1 or len(authority_matches) > 1:
            raise ValueError(
                "Registered agent identity is ambiguous; offboarding was refused."
            )

        loaded_id = (
            _loaded_agent_did(loaded_matches[0]) if loaded_matches else None
        )
        authority_id = authority_matches[0][0] if authority_matches else None
        if loaded_id and authority_id and loaded_id != authority_id:
            raise ValueError(
                "Registered agent identity conflicts with live scheduler authority; "
                "offboarding was refused."
            )
        if authority_id:
            authority_config = authority_matches[0][1][1]
            if authority_config != config:
                raise ValueError(
                    "Persisted agent registration changed from scheduler authority; "
                    "offboarding was refused."
                )
        if loaded_id and not require_config_identity:
            return loaded_id
        if authority_id and not require_config_identity:
            return authority_id

        # Scheduler authority was seeded only after resolving this exact
        # config snapshot to ``authority_id``. Its config equality check above
        # is therefore the durable config-identity witness, with no second
        # immutable SQLite read needed while the tenant may be live in WAL.
        if authority_id:
            return authority_id

        if loaded_id:
            live_storage_path = vars(loaded_matches[0]).get("storage_path")
            if isinstance(live_storage_path, (str, Path)):
                try:
                    configured_storage_path = (
                        config.resolve_data_dir(self._base_data_dir)
                        / "kestrel_prime.db"
                    ).resolve()
                    resolved_live_storage_path = Path(
                        live_storage_path
                    ).expanduser().resolve()
                except (OSError, RuntimeError) as exc:
                    raise ValueError(
                        "Loaded agent storage identity is unavailable; "
                        "offboarding was refused."
                    ) from exc
                if resolved_live_storage_path != configured_storage_path:
                    raise ValueError(
                        "Registered agent identity changed from the live storage "
                        "slot; offboarding was refused."
                    )
                return loaded_id

        try:
            resolved_dir = config.resolve_data_dir(self._base_data_dir)
            agent_id = await read_anchor_agent_did(
                str(resolved_dir),
                mode=AgentDIDLookupMode.COLD_READ_ONLY,
            )
        except Exception as exc:
            raise ValueError(
                "Registered agent identity is unavailable; offboarding was refused."
            ) from exc
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError(
                "Registered agent identity is unavailable; offboarding was refused."
            )

        # Recheck after I/O so a concurrent cold wake cannot replace the
        # registration with a different DID between witness and DELETE.
        async with self._lock:
            _published_name, current = self._published_agent_binding(name)
            current_id = _loaded_agent_did(current) if current is not None else None
            _authority_name, known_id = self._scheduler_authority_binding_by_name(
                name
            )
            did_authority = self._scheduler_authority_by_did.get(agent_id)
        if (current_id and current_id != agent_id) or (
            known_id and known_id != agent_id
        ) or (
            did_authority is not None
            and self._canonical_agent_name(did_authority[0]) != canonical_name
        ):
            raise ValueError(
                "Registered agent identity changed during offboarding admission; "
                "offboarding was refused."
            )
        return agent_id

    def get_agent_name(self, agent_id: str) -> Optional[str]:
        """Get the name for an agent by its DID."""
        name = self._agent_names.get(agent_id)
        if name is None:
            return None
        agent = self._agents.get(name)
        if agent is not None and self._agent_route_is_fenced(name, agent):
            return None
        return name

    async def remove_agent(
        self,
        name: str,
        *,
        offboard_runtime: bool = False,
        known_agent_id: Optional[str] = None,
        known_agent_config: Optional[LocalAgentConfig] = None,
        offboarding_admission: Optional[RuntimeOffboardingAdmission] = None,
        _spawn_rollback_admission: Optional[AgentOperationAdmission] = None,
        _scheduler_lifecycle_lock_held: bool = False,
        _preserve_scheduler_authority: bool = False,
        _terminal_descendant_fence_active: bool = False,
        _prestarted_spawn_retirement: Optional[
            SpawnRetirementAdmission
        ] = None,
        _lifecycle_cleanup_expected_agent_id: Optional[str] = None,
        _allow_stopped_persistent_descendants: bool = False,
    ) -> bool:
        """Stop/unpublish an agent and optionally offboard its runtime tree.

        Destructive filesystem cleanup is admitted before unpublication, but
        it is awaited only after all manager, A2A, and scheduler lifecycle
        locks have been released. A slow filesystem therefore cannot wedge
        unrelated tenant lifecycle operations. The wait is bounded; timeout
        or caller cancellation leaves the exact cleanup worker manager-owned
        and reports cleanup as pending without restoring a stopped agent.
        """

        if _spawn_rollback_admission is not None and (
            _spawn_rollback_admission.canonical_name
            != self._canonical_agent_name(name)
        ):
            raise ValueError("spawn rollback admission does not own this agent name")
        if _allow_stopped_persistent_descendants and offboard_runtime:
            raise ValueError(
                "stopped persistent descendants may be retained only by a "
                "non-destructive fleet shutdown"
            )
        if _prestarted_spawn_retirement is not None:
            if not offboard_runtime or _spawn_rollback_admission is not None:
                raise ValueError(
                    "prestarted spawn retirement requires destructive offboarding"
                )
            if (
                _prestarted_spawn_retirement.witness.child_name.casefold()
                != name.casefold()
            ):
                raise ValueError(
                    "prestarted spawn retirement does not own this agent name"
                )
        if _preserve_scheduler_authority and not _scheduler_lifecycle_lock_held:
            raise ValueError(
                "scheduler authority may be preserved only by its current "
                "cold-wake lifecycle owner"
            )
        if _spawn_rollback_admission is None:
            withdrawals = []
            join_cancelled = await self._join_active_spawn_before_removal(name, withdrawals=withdrawals)
            if join_cancelled:
                raise withdrawals[-1] if withdrawals else asyncio.CancelledError()
            async with self._lock:
                if self._active_quarantined_cleanup_name_is_reserved(
                    self._canonical_agent_name(name)
                ):
                    raise RuntimeError(
                        f"Agent {name!r} has unresolved quarantined cleanup; "
                        "removal was refused."
                    )
        if (
            offboard_runtime
            and _spawn_rollback_admission is None
            and not _terminal_descendant_fence_active
        ):
            async with self._lock:
                _published_name, published = self._published_agent_binding(name)
                parent_dids = set(_loaded_agent_bound_dids(published))
                parent_did = _loaded_agent_did(published)
                if not isinstance(parent_did, str) or not parent_did:
                    parent_did = known_agent_id
                if not isinstance(parent_did, str) or not parent_did:
                    _authority_name, parent_did = (
                        self._scheduler_authority_binding_by_name(name)
                    )
                if isinstance(parent_did, str):
                    parent_dids.add(parent_did)
                    existing_descendants = self._spawned_descendant_names(
                        parent_dids
                    )
                    if any(
                        child_name in self._child_budgets
                        for child_name in existing_descendants
                    ):
                        raise ValueError(
                            f"Cannot remove '{name}' directly: it has budgeted child "
                            "agents. Terminate children first."
                        )
                    if existing_descendants:
                        raise RuntimeError(
                            "Refusing destructive removal of an agent with "
                            "active spawned descendants"
                        )
            if parent_dids:
                fences = []
                try:
                    for fenced_parent_did in sorted(parent_dids):
                        fences.append(
                            await self.begin_terminal_descendant_spawn_fence(
                                fenced_parent_did
                            )
                        )
                    async with self._lock:
                        descendants = self._spawned_descendant_names(parent_dids)
                        if any(
                            child_name not in self._child_budgets
                            for child_name in descendants
                        ):
                            raise RuntimeError(
                                "Refusing destructive removal of an agent with "
                                "active spawned descendants"
                            )
                    return await self.remove_agent(
                        name,
                        offboard_runtime=offboard_runtime,
                        known_agent_id=known_agent_id,
                        known_agent_config=known_agent_config,
                        offboarding_admission=offboarding_admission,
                        _spawn_rollback_admission=_spawn_rollback_admission,
                        _scheduler_lifecycle_lock_held=(_scheduler_lifecycle_lock_held),
                        _preserve_scheduler_authority=(_preserve_scheduler_authority),
                        _terminal_descendant_fence_active=True,
                        _prestarted_spawn_retirement=(
                            _prestarted_spawn_retirement
                        ),
                        _lifecycle_cleanup_expected_agent_id=(
                            _lifecycle_cleanup_expected_agent_id
                        ),
                        _allow_stopped_persistent_descendants=(
                            _allow_stopped_persistent_descendants
                        ),
                    )
                finally:
                    for fence in reversed(fences):
                        self.end_terminal_descendant_spawn_fence(fence)
        if offboarding_admission is not None and (
            not offboard_runtime
            or not isinstance(offboarding_admission, RuntimeOffboardingAdmission)
        ):
            raise TypeError(
                "offboarding_admission requires destructive offboarding and a "
                "RuntimeOffboardingAdmission witness"
            )

        destructive_spawn_witness = _prestarted_spawn_retirement
        if offboard_runtime and _spawn_rollback_admission is None:
            if destructive_spawn_witness is None:
                destructive_spawn_witness = (
                    await self._begin_destructive_spawn_retirement(
                        name,
                        known_agent_id=known_agent_id,
                    )
                )

        pending_offboarding: list[InflightRuntimeOffboarding] = []
        removed = False
        primary_failure: BaseException | None = None
        try:
            removed = await self._remove_agent_serialized(
                name,
                offboard_runtime=offboard_runtime,
                known_agent_id=known_agent_id,
                known_agent_config=known_agent_config,
                lifecycle_cleanup_expected_agent_id=(
                    _lifecycle_cleanup_expected_agent_id
                ),
                pending_offboarding=pending_offboarding,
                offboarding_admission=offboarding_admission,
                scheduler_lifecycle_lock_held=(
                    _scheduler_lifecycle_lock_held
                ),
                preserve_scheduler_authority=_preserve_scheduler_authority,
                allow_stopped_persistent_descendants=(
                    _allow_stopped_persistent_descendants
                ),
            )
        except BaseException as exc:
            primary_failure = exc

        # A record enters ``pending_offboarding`` only after the cleanup task
        # has been created and registered under the manager lock. Mark the
        # witness even when later reconciliation/cancellation fails so a cold
        # DELETE never restores autostart registration over admitted cleanup.
        if pending_offboarding and offboarding_admission is not None:
            offboarding_admission.started = True

        offboarding_failure: BaseException | None = None
        if pending_offboarding:
            if len(pending_offboarding) != 1:
                raise RuntimeError("one agent removal admitted multiple offboardings")
            (
                _offboarding_cancelled,
                offboarding_failure,
            ) = await self._finish_agent_runtime_offboarding(
                pending_offboarding[0],
                cancellation_already_observed=_contains_lifecycle_cancellation(
                    primary_failure
                ),
            )

        retirement_failure: BaseException | None = None
        try:
            await self._settle_destructive_spawn_retirement(
                destructive_spawn_witness
            )
        except BaseException as exc:
            retirement_failure = exc

        outcomes: list[BaseException] = []
        if primary_failure is not None:
            outcomes.append(primary_failure)
        # Every actual withdrawal from the administrative wait is already in
        # primary_failure or offboarding_failure. A boolean (including genuine
        # source cancellation) cannot manufacture another caller exception.
        if offboarding_failure is not None:
            outcomes.append(offboarding_failure)
        if retirement_failure is not None:
            outcomes.append(retirement_failure)
        if len(outcomes) == 1:
            raise outcomes[0]
        if outcomes:
            if any(is_execution_control_error(error) for error in outcomes):
                raise execution_finite_error(*outcomes)
            raise BaseExceptionGroup(
                "Agent removal had multiple terminal outcomes", outcomes
            )
        if removed and offboard_runtime and known_agent_id is not None:
            # The general administrative DELETE removes the startup row before
            # entering the manager. A successful exact-DID runtime offboarding
            # is therefore the terminal proof that this durable spawn
            # reservation can leave the cap, even though relationship pruning
            # already ran through the ordinary single-agent path.
            async with self._lock:
                self._retire_persistent_spawn_registration(
                    name,
                    known_agent_id,
                )
        return removed

    async def _join_active_spawn_before_removal(self, name: str, *, withdrawals=None) -> bool:
        """Fence DELETE behind the spawn that still owns receipt rollback.

        A published child can remain inside provider I/O before governance
        commit.  Its graph is the sole durable receipt-revocation handle, so a
        concurrent remover must join that spawn before it may shut the child
        down.  The spawn's own terminal exception belongs to its caller; this
        remover continues against the authoritative post-spawn state.
        """

        async with self._lock:
            admission = self._agent_operations.get(
                self._canonical_agent_name(name)
            )
            spawn_task = (
                admission.spawn_task
                if admission is not None
                and admission.kind in {"spawn", "direct-spawn-test"}
                else None
            )
        if spawn_task is None:
            return False
        current_task = asyncio.current_task()
        delegated_admission = (
            self._admission_delegate_tasks.get(current_task)
            if current_task is not None
            else None
        )
        if spawn_task is current_task or delegated_admission is admission:
            if admission is not None and not admission.committed:
                # Ready hooks run inside the spawn owner.  Allowing that same
                # task to shut down its child closes the only graph handle before
                # the outer rollback can revoke the signed receipt.  The explicit
                # rollback admission bypasses this join and remains the sole
                # legal same-task removal before governance commits.
                raise RuntimeError(
                    "Cannot remove an uncommitted spawned agent before its "
                    "governance commit; the spawn owner must revoke its receipt first"
                )
            return False
        observed = [] if withdrawals is None else withdrawals
        cancelled, failure = await await_lifecycle_task_completion(spawn_task, withdrawals=observed)
        if failure is not None and is_execution_control_error(failure):
            raise execution_finite_error(failure, *observed)
        return cancelled

    async def _remove_agent_serialized(
        self,
        name: str,
        *,
        offboard_runtime: bool,
        known_agent_id: Optional[str],
        known_agent_config: Optional[LocalAgentConfig],
        lifecycle_cleanup_expected_agent_id: Optional[str],
        pending_offboarding: list[InflightRuntimeOffboarding],
        offboarding_admission: Optional[RuntimeOffboardingAdmission],
        scheduler_lifecycle_lock_held: bool = False,
        preserve_scheduler_authority: bool = False,
        allow_stopped_persistent_descendants: bool = False,
    ) -> bool:
        """Stop and unpublish an agent while serializing with cold wakes.

        ``offboard_runtime`` is an explicit destructive intent. Ordinary host
        shutdown/restart leaves it false so an agent's isolated-feature venv,
        credentials, configuration, and state survive process teardown. Only
        administrative deprovisioning and rollback of an uncommitted child may
        set it true.

        The shared per-DID lock is acquired before authority is revoked and
        held through shutdown/unpublication.  A hosted executor that holds the
        same lock cannot observe stale config and re-load this agent after an
        administrative DELETE. If shutdown fails and the agent remains live,
        restore the exact prior authority. If shutdown succeeds but requested
        offboarding fails, routing and authority stay withdrawn and
        :class:`RuntimeOffboardingRetainedError` reports the retained tree.
        """
        if type(offboard_runtime) is not bool:
            raise TypeError("offboard_runtime must be a bool")
        if known_agent_id is not None and (
            not offboard_runtime
            or type(known_agent_id) is not str
            or not known_agent_id
        ):
            raise TypeError(
                "known_agent_id requires destructive offboarding and a non-empty DID"
            )
        if known_agent_config is not None and (
            known_agent_id is None
            or not offboard_runtime
            or not isinstance(known_agent_config, LocalAgentConfig)
        ):
            raise TypeError(
                "known_agent_config requires destructive offboarding, a known DID, "
                "and a LocalAgentConfig"
            )
        if lifecycle_cleanup_expected_agent_id is not None and (
            type(lifecycle_cleanup_expected_agent_id) is not str
            or not lifecycle_cleanup_expected_agent_id
            or known_agent_id is not None
        ):
            raise TypeError(
                "lifecycle cleanup requires one non-empty expected agent DID"
            )
        expected_agent_id = known_agent_id or lifecycle_cleanup_expected_agent_id

        async with self._lock:
            published_name, current = self._published_agent_binding(name)
            agent_id = _loaded_agent_did(current) if current is not None else None
            if agent_id and expected_agent_id and agent_id != expected_agent_id:
                raise ValueError(
                    "Registered agent identity does not match the loaded agent; "
                    "removal was refused."
                )
            authority_name, authority_id = self._scheduler_authority_binding_by_name(
                name
            )
            if not isinstance(agent_id, str) or not agent_id:
                # A scheduler can be partway through a cold load while the
                # agent is still absent from ``_agents``.  The live authority
                # registry is the only durable-in-process witness for that
                # configured DID at this point.  Use it to wait on the same
                # lifecycle lock and revoke the desired state, rather than
                # returning a misleading 404 and letting the already-claimed
                # cold wake publish the agent immediately afterwards.
                agent_id = authority_id
            if agent_id and expected_agent_id and agent_id != expected_agent_id:
                raise ValueError(
                    "Registered agent identity does not match scheduler authority; "
                    "removal was refused."
                )
            if not agent_id and known_agent_id:
                agent_id = known_agent_id
            # From this point onward, every routing mutation uses the exact
            # published/authorized spelling. A case-variant administrative
            # request must never miss a live process yet still reach its
            # canonical DID's destructive cleanup.
            name = published_name or authority_name or name

        if not isinstance(agent_id, str) or not agent_id:
            async with self._a2a_lifecycle_lock:
                return await self._remove_agent_without_scheduler_lifecycle(
                    name,
                    offboard_runtime=offboard_runtime,
                    pending_offboarding=pending_offboarding,
                    offboarding_admission=offboarding_admission,
                    allow_stopped_persistent_descendants=(
                        allow_stopped_persistent_descendants
                    ),
                )

        cold_identity_offboarding: Optional[
            tuple[
                str,
                Optional[tuple[str, LocalAgentConfig]],
                Optional[LocalAgentConfig],
            ]
        ] = None
        @asynccontextmanager
        async def scheduler_writer():
            if scheduler_lifecycle_lock_held:
                # Hosted cold execution owns this exact DID's non-reentrant
                # writer until load_agent returns. Readiness rollback is part
                # of that same operation and must not acquire it recursively.
                yield
                return
            async with self.scheduler_lifecycle_lock(agent_id):
                yield

        async with scheduler_writer():
            async with self._a2a_lifecycle_lock:
                # Re-read after waiting: another lifecycle operation may have
                # completed first. The exact published key may differ from the
                # request only by case; retain that key through every mutation.
                published_name, current = self._published_agent_binding(name)
                if published_name is not None:
                    name = published_name
                current_did = (
                    _loaded_agent_did(current) if current is not None else None
                )
                authority = self.scheduler_authority_for(agent_id)
                if current is None:
                    # DELETE won the race with a cold scheduler load. Revoke
                    # desired state while the lifecycle writers are held, then
                    # admit destructive I/O only after releasing them. The
                    # separate manager-lock admission below owns the terminal
                    # seal check and inflight registration atomically.
                    if authority is not None and self._canonical_agent_name(
                        authority[0]
                    ) == self._canonical_agent_name(name):
                        name = authority[0]
                        revoked = self._revoke_scheduler_authority(name, agent_id)
                        if offboard_runtime:
                            cold_identity_offboarding = (
                                name,
                                revoked,
                                revoked[1] if revoked is not None else known_agent_config,
                            )
                        else:
                            logger.info(
                                "Revoked cold scheduler authority for agent %r",
                                name,
                            )
                            withdrawals: list[BaseException] = []
                            reconciliation_cancelled = (
                                await self._reconcile_fully_removed_child_tracking(
                                    withdrawals=withdrawals,
                                )
                            )
                            terminal = execution_finite_error(
                                *withdrawals, retain_originals=True,
                                isolate_control_originals=True,
                            )
                            if terminal is not None:
                                raise terminal
                            if reconciliation_cancelled:
                                raise asyncio.CancelledError()
                            return True
                    elif known_agent_id == agent_id:
                        if authority is not None:
                            raise ValueError(
                                "Registered agent DID belongs to a different routing "
                                "name; offboarding was refused."
                            )
                        self._refuse_creditor_with_open_obligations(name, agent_id)
                        if self._has_budgeted_descendants(
                            name,
                            known_agent_id=agent_id,
                        ):
                            raise ValueError(
                                f"Cannot remove '{name}' directly: it has budgeted "
                                "child agents. Use terminate_child, which cascades "
                                "and releases nested budgets leaf-first (#2113)."
                            )
                        if await self._has_authoritative_descendants_under_lease(
                            name,
                            known_agent_id=agent_id,
                            allow_stopped_persistent=(
                                allow_stopped_persistent_descendants
                            ),
                        ):
                            raise ValueError(
                                f"Cannot remove '{name}' directly: it has signed "
                                "child agents. Use terminate_child, which removes "
                                "durable descendants before their authority parent."
                            )
                        identity_config = (
                            known_agent_config or self._created_configs.get(name)
                        )
                        if (
                            self._hosted_agent_runtime_factory_configured(
                                os.environ.get("KESTREL_DB_BACKEND", "sqlite"),
                                os.environ.get("KESTREL_DATABASE_URL"),
                            )
                            and identity_config is None
                        ):
                            raise ValueError(
                                "Registered hosted agent configuration is unavailable; "
                                "offboarding was refused before filesystem cleanup."
                            )
                        revoked = self._revoke_scheduler_authority(name, agent_id)
                        cold_identity_offboarding = (
                            name,
                            revoked,
                            identity_config,
                        )
                    else:
                        return await self._remove_agent_without_scheduler_lifecycle(
                            name,
                            offboard_runtime=offboard_runtime,
                            pending_offboarding=pending_offboarding,
                            offboarding_admission=offboarding_admission,
                            allow_stopped_persistent_descendants=(
                                allow_stopped_persistent_descendants
                            ),
                        )
                else:
                    if current_did != agent_id:
                        # This DELETE resolved ``name`` to ``agent_id`` before it
                        # waited for that DID's scheduler writer. A replacement
                        # identity may publish after an earlier same-name DELETE
                        # completes. Never remove that replacement while holding
                        # the obsolete identity's lifecycle lock.
                        logger.info(
                            "Agent %r changed identity while waiting for removal; "
                            "refusing to remove the replacement",
                            name,
                        )
                        return False

                    revoked = None
                    if (
                        not preserve_scheduler_authority
                        and authority is not None
                        and self._canonical_agent_name(
                            authority[0]
                        ) == self._canonical_agent_name(name)
                    ):
                        revoked = self._revoke_scheduler_authority(
                            authority[0], agent_id
                        )
                    try:
                        removed = await self._remove_agent_without_scheduler_lifecycle(
                            name,
                            offboard_runtime=offboard_runtime,
                            pending_offboarding=pending_offboarding,
                            offboarding_admission=offboarding_admission,
                            allow_stopped_persistent_descendants=(
                                allow_stopped_persistent_descendants
                            ),
                        )
                    except BaseException:
                        if self._published_agent_binding(name)[1] is not None:
                            self._restore_scheduler_authority(agent_id, revoked)
                        raise
                    if not removed:
                        self._restore_scheduler_authority(agent_id, revoked)
                    else:
                        (
                            onboarding_cancelled,
                            onboarding_failure,
                        ) = await self._rollback_host_onboarding(name, current)
                        onboarding_outcomes: list[BaseException] = []
                        if onboarding_cancelled:
                            onboarding_outcomes.append(asyncio.CancelledError())
                        if onboarding_failure is not None:
                            onboarding_outcomes.append(onboarding_failure)
                        _raise_lifecycle_outcomes(
                            f"Agent {name!r} removal and provisional host "
                            "onboarding rollback had terminal outcomes",
                            onboarding_outcomes,
                        )
                    return removed

        assert cold_identity_offboarding is not None
        cold_name, revoked, cold_config = cold_identity_offboarding
        withdrawals = []
        admitted, admission_cancelled = (
            await self._admit_agent_runtime_offboarding_identity(
                name=cold_name,
                agent_id=agent_id,
                config=cold_config,
                revoked=revoked,
                pending_offboarding=pending_offboarding,
                withdrawals=withdrawals,
                retire_persistent_registration=(
                    offboarding_admission is not None
                    or self._has_exact_persistent_spawn_registration(
                        cold_name,
                        agent_id,
                    )
                ),
            )
        )
        if not admitted:
            logger.warning(
                "Refusing identity offboarding of agent %r after terminal manager "
                "shutdown handoffs were sealed",
                cold_name,
            )
            if admission_cancelled:
                raise withdrawals[-1] if withdrawals else asyncio.CancelledError()
            return False
        try:
            reconciliation_cancelled = (
                await self._reconcile_fully_removed_child_tracking(
                    withdrawals=withdrawals,
                )
            )
        except BaseException as error:
            raise execution_finite_error(error, *withdrawals)
        terminal = execution_finite_error(
            *withdrawals, retain_originals=True, isolate_control_originals=True,
        )
        if terminal is not None:
            raise terminal
        logger.info(
            "Offboarded registered cold agent %r by durable identity",
            cold_name,
        )
        if admission_cancelled or reconciliation_cancelled:
            raise withdrawals[-1] if withdrawals else asyncio.CancelledError()
        return True

    def _handoff_shutdown_to_quarantined_reaper(
        self,
        *,
        name: str,
        agent: KestrelAgent,
        shutdown_task: "asyncio.Future[object]",
        offboard_runtime: bool,
        retire_persistent_registration: bool = False,
    ) -> bool:
        """Retain durable shutdown cleanup without extending a removal timeout.

        The handoff is deliberately opt-in.  A legacy/test agent without the
        concrete lifecycle contract continues through the conservative join
        path below; only an agent that explicitly promises to preserve its
        durable owner/storage may be withdrawn while its reaper is live.
        """
        if self._quarantined_shutdown_handoffs_sealed:
            return False
        if not _has_shutdown_reaper_handoff_contract(agent):
            return False
        handoff = getattr(type(agent), "handoff_shutdown_to_reaper")
        shutdown_reaper = handoff(agent, shutdown_task)
        if not isinstance(shutdown_reaper, asyncio.Future):
            raise TypeError(
                "agent shutdown reaper handoff must return an asyncio future"
            )
        # Storage lets go only once the reaper's shutdown has closed it.
        self._retain_agent_storage(name, agent, shutdown=shutdown_reaper)

        async def finish_shutdown_and_optional_offboarding() -> object:
            withdrawals: list[BaseException] = []
            _cancelled, failure = await await_lifecycle_task_completion(
                shutdown_reaper, withdrawals=withdrawals,
            )
            if failure is not None:
                raise execution_finite_error(
                    failure, *withdrawals, retain_originals=True,
                    isolate_control_originals=True,
                )
            if withdrawals:
                raise execution_finite_error(*withdrawals, retain_originals=True)
            if offboard_runtime:
                (
                    cleanup_cancelled,
                    cleanup_failure,
                ) = await self._offboard_agent_runtime_namespace(
                    agent,
                    name=name,
                    retire_persistent_registration=retire_persistent_registration,
                    withdrawals=withdrawals,
                )
                if cleanup_failure is not None:
                    raise execution_finite_error(
                        cleanup_failure, *withdrawals, retain_originals=True,
                        isolate_control_originals=True,
                    )
                if withdrawals:
                    raise execution_finite_error(*withdrawals, retain_originals=True)
                if self._releases().deferred(name):
                    # Not a failure: the removal runs once storage lets go.
                    return AgentReleaseDeferred(
                        agent_name=name, reason="its storage is still retiring",
                    )
                from kestrel_sovereign.features.isolated_runtime import (
                    RuntimeNamespaceCleanupOutcome,
                )

                return RuntimeNamespaceCleanupOutcome.REMOVED
            return None

        # The retained reaper always owns durable agent shutdown. It owns
        # tenant-tree deletion only when the original caller carried explicit
        # offboarding intent; timeout/cancellation must never turn an ordinary
        # host restart into deprovisioning.
        reaper_task = asyncio.create_task(
            finish_shutdown_and_optional_offboarding(),
            name=(
                f"agent_runtime_offboard:{name}"
                if offboard_runtime
                else f"agent_shutdown_reaper:{name}"
            ),
        )

        cancel_remote_work = getattr(agent, "cancel_retained_remote_work", None)
        self._retain_quarantined_cleanup(
            name=name,
            agent_id=_loaded_agent_did(agent) or "<unknown>",
            task=reaper_task,
            runtime_outcome_required=offboard_runtime,
            cancel_remote_work=(
                cancel_remote_work if callable(cancel_remote_work) else None
            ),
        )
        logger.warning(
            "Handed agent %r to quarantined shutdown cleanup; routing is "
            "withdrawn but durable owner/storage remain retained until it settles.",
            name,
        )
        return True

    async def _offboard_agent_runtime_namespace(
        self,
        agent: KestrelAgent,
        *,
        name: Optional[str] = None,
        retire_persistent_registration: bool = False,
        withdrawals: list[BaseException] | None = None,
    ) -> tuple[bool, Optional[BaseException]]:
        """Join deletion owned by an already-retained shutdown reaper.

        This path is intentionally unbounded only inside the manager-owned
        quarantine task; it never runs under manager, A2A, or scheduler
        lifecycle locks. Direct administrative deletion uses the bounded
        inflight path below. The removal is admitted through
        ``release_agent_resources``: while the agent's storage is still
        retiring it is deferred to the agent's handle, which is not a
        failure, and ``(False, None)`` is returned (#4328).
        """

        agent_id = _loaded_agent_did(agent) or "<unknown>"
        agent_name = self._agent_names.get(agent_id)
        if type(agent_name) is not str or not agent_name:
            agent_name = agent_id
        release_name = name or agent_name
        outcome = self._releases().release_agent_resources(
            release_name,
            AgentRelease(runtime=RuntimeNamespaceRelease(
                agent_name=release_name,
                agent_id=agent_id,
                runtime_path=_agent_runtime_path(agent),
                retire_persistent_registration=retire_persistent_registration,
                registered=False,
                agent=agent,
            )),
            agent_id=_loaded_agent_did(agent),
        )
        if isinstance(outcome, AgentReleaseDeferred):
            return False, None
        cleanup = outcome.admission.runtime_removal
        cancelled, _finite_failure = await cleanup.join(
            _loaded_agent_did(agent) or "unknown", withdrawals=withdrawals,
        )
        if cleanup.failure is not None:
            return cancelled, cleanup.failure
        result = cleanup.admission.task.result()
        return cancelled, _runtime_offboarding_outcome_error(
            agent_name=agent_name,
            agent_id=agent_id,
            result=result,
        )

    def _register_runtime_offboarding(
        self, operation, *, name: str, agent_id: str, runtime_path,
    ) -> InflightRuntimeOffboarding:
        """Root accepted deletion before publishing its completion observer."""
        admission, opening = OwnedTaskAdmission(), None
        try:
            task = create_owned_task(
                operation(), name=f"isolated_runtime_namespace_offboard:{name}",
                retain_originals=True, admission=admission,
            )
        except BaseException as error:
            task, opening = admission.task, error
            if task is None:
                raise
        record = InflightRuntimeOffboarding(
            agent_name=name, agent_id=agent_id, runtime_path=runtime_path,
            task=task, publication_error=opening,
        )
        key = id(task)
        self._inflight_runtime_offboardings[key] = record
        def retire_inflight(completed):
            self._inflight_runtime_offboardings.pop(key, None)
        try:
            task.add_done_callback(retire_inflight)
        except BaseException as error:
            # The caller receives the SAME accepted record even when observer
            # publication fails. That failure cannot restore deleted authority.
            record = replace(record, publication_error=execution_observation_error(opening, error))
            self._inflight_runtime_offboardings[key] = record
        return record

    def _start_agent_runtime_offboarding(
        self,
        *,
        name: str,
        agent: KestrelAgent,
        retire_persistent_registration: bool = False,
    ) -> InflightRuntimeOffboarding:
        """Admit secure deletion while removal still owns the manager lock."""

        return self._admit_runtime_offboarding_record(RuntimeNamespaceRelease(
            agent_name=name,
            agent_id=_loaded_agent_did(agent) or "<unknown>",
            runtime_path=_agent_runtime_path(agent),
            retire_persistent_registration=retire_persistent_registration,
            agent=agent,
        ))

    def _admit_runtime_offboarding_record(
        self, runtime: RuntimeNamespaceRelease,
    ) -> InflightRuntimeOffboarding:
        """Admit one administrative removal through ``release_agent_resources``.

        A removal deferred until the agent's storage lets go is returned as
        an already-settled record whose result is the deferral; the bounded
        administrative wait reports it as cleanup still pending (#4328).
        """
        outcome = self._releases().release_agent_resources(
            runtime.agent_name, AgentRelease(runtime=runtime),
            agent_id=runtime.agent_id,
        )
        if isinstance(outcome, AgentResourcesReleased):
            return outcome.admission.runtime_removal
        deferred: "asyncio.Future[object]" = asyncio.get_running_loop().create_future()
        deferred.set_result(outcome)
        return InflightRuntimeOffboarding(
            agent_name=runtime.agent_name,
            agent_id=runtime.agent_id,
            runtime_path=runtime.runtime_path,
            task=deferred,
        )

    async def _admit_agent_runtime_offboarding_identity(
        self,
        *,
        name: str,
        agent_id: str,
        config: Optional[LocalAgentConfig],
        revoked: Optional[tuple[str, LocalAgentConfig]],
        pending_offboarding: list[InflightRuntimeOffboarding],
        retire_persistent_registration: bool = False,
        withdrawals: Optional[list[BaseException]] = None,
    ) -> tuple[bool, bool]:
        """Atomically seal-check and register one cold-identity deletion.

        Callers deliberately release scheduler and A2A lifecycle writers
        before entering this method.  The manager lock is the sole
        linearization boundary shared with terminal drain sealing: either the
        inflight task is registered before the seal and the drain joins it, or
        the sealed refusal restores desired-state revocation without starting
        filesystem work.  Cancellation is remembered only after that ownership
        decision has completed.
        """

        cancelled = await self._acquire_manager_lifecycle_lock(
            self._lock,
            name="agent_manager:admit_identity_runtime_offboarding",
            message="Unable to serialize identity runtime offboarding admission",
            withdrawals=withdrawals,
        )
        try:
            if self._quarantined_shutdown_handoffs_sealed:
                if revoked is not None:
                    self._restore_scheduler_authority(agent_id, revoked)
                else:
                    self._scheduler_revoked_names.discard(name)
                    self._scheduler_revoked_dids.discard(agent_id)
                return False, cancelled
            try:
                record = self._start_agent_runtime_offboarding_identity(
                    name=name,
                    agent_id=agent_id,
                    config=config,
                    retire_persistent_registration=(
                        retire_persistent_registration
                    ),
                )
            except BaseException:
                if revoked is not None:
                    self._restore_scheduler_authority(agent_id, revoked)
                else:
                    self._scheduler_revoked_names.discard(name)
                    self._scheduler_revoked_dids.discard(agent_id)
                raise
            pending_offboarding.append(record)
            return True, cancelled
        finally:
            self._lock.release()

    def _start_agent_runtime_offboarding_identity(
        self,
        *,
        name: str,
        agent_id: str,
        config: Optional[LocalAgentConfig] = None,
        retire_persistent_registration: bool = False,
    ) -> InflightRuntimeOffboarding:
        """Register deletion for a cold agent while the caller owns ``_lock``."""

        from kestrel_sovereign.features.isolated_runtime import (
            resolve_isolated_runtime_namespace,
            resolve_legacy_isolated_runtime_root,
        )

        scope = None
        if self._hosted_agent_runtime_factory_configured(
            os.environ.get("KESTREL_DB_BACKEND", "sqlite"),
            os.environ.get("KESTREL_DATABASE_URL"),
        ):
            root, namespace = self._isolated_runtime_scope(agent_id)
            scope = resolve_isolated_runtime_namespace(root, namespace)
        legacy_root = None
        if scope is not None and config is not None:
            resolved_data_dir = config.resolve_data_dir(self._base_data_dir)
            try:
                data_dir_metadata = resolved_data_dir.stat(follow_symlinks=False)
            except FileNotFoundError:
                data_dir_metadata = None
            if data_dir_metadata is not None:
                if not stat.S_ISDIR(data_dir_metadata.st_mode):
                    raise ValueError(
                        "Registered agent data directory is unsafe; offboarding "
                        "was refused."
                    )
                legacy_root = resolve_legacy_isolated_runtime_root(
                    resolved_data_dir / "feature_venvs",
                    scope,
                )

        # A concurrent destructive owner may already have admitted this DID
        # before routing disappeared.  Join that exact worker instead of
        # launching two recursive deletions against the same tenant tree.
        for existing in self._inflight_runtime_offboardings.values():
            if existing.agent_id == agent_id:
                return existing
        return self._admit_runtime_offboarding_record(RuntimeNamespaceRelease(
            agent_name=name,
            agent_id=agent_id,
            runtime_path=scope.path if scope is not None else None,
            retire_persistent_registration=retire_persistent_registration,
            scope=scope,
            owner=agent_id,
            legacy_root=legacy_root,
        ))

    def _retain_timed_out_runtime_offboarding(
        self, record: InflightRuntimeOffboarding
    ) -> None:
        """Publish bounded operational ownership unless a terminal drain owns it."""

        if self._quarantined_shutdown_handoffs_sealed:
            # The inflight registry was populated before the seal and is part
            # of the terminal drain's join set. Registering a second owner
            # after the seal would instead race the drain's empty snapshot.
            return
        if any(existing.task is record.task for existing in self._quarantined_shutdown_reapers.values()):
            return
        self._retain_quarantined_cleanup(
            name=record.agent_name,
            agent_id=record.agent_id,
            task=record.task,
            runtime_outcome_required=True,
        )

    async def _finish_agent_runtime_offboarding(
        self,
        record: InflightRuntimeOffboarding,
        *,
        cancellation_already_observed: bool,
    ) -> tuple[bool, Optional[BaseException]]:
        """Bound an administrative wait without cancelling filesystem cleanup."""

        def retained(
            cause: BaseException,
            *,
            cleanup_pending: bool = False,
        ) -> RuntimeOffboardingRetainedError:
            return RuntimeOffboardingRetainedError(
                agent_name=record.agent_name,
                agent_id=record.agent_id,
                runtime_path=record.runtime_path,
                cause=cause,
                cleanup_pending=cleanup_pending,
            )

        observations = []
        async def finish():
            if cancellation_already_observed and not record.task.done():
                self._retain_timed_out_runtime_offboarding(record)
                return False, retained(
                    RuntimeError("runtime offboarding continues after cancellation"),
                    cleanup_pending=True,
                )

            try:
                done, _ = await asyncio.wait(
                    {record.task}, timeout=RUNTIME_OFFBOARD_TIMEOUT_S
                )
            except BaseException as observation:
                observations.append(observation)
                if not record.task.done():
                    self._retain_timed_out_runtime_offboarding(record)
                    return _contains_lifecycle_cancellation(observation), retained(
                        RuntimeError("runtime offboarding continues after observation failure"),
                        cleanup_pending=True,
                    )
                # Failed observation cannot change the physically completed
                # worker's actual REMOVED/retained outcome below.
                done = {record.task}

            if not done:
                self._retain_timed_out_runtime_offboarding(record)
                return False, retained(
                    TimeoutError(
                        "secure runtime offboarding exceeded its administrative wait bound"
                    ),
                    cleanup_pending=True,
                )
            failure = owned_task_error(record.task)
            if record.task.cancelled() and not is_execution_control_error(failure):
                return cancellation_already_observed, retained(
                    RuntimeError("secure runtime offboarding task was cancelled")
                )
            if failure is None:
                result = record.task.result()
                if isinstance(result, AgentReleaseDeferred):
                    return cancellation_already_observed, retained(
                        RuntimeError(
                            "runtime offboarding waits until the agent's "
                            "storage has let go"
                        ),
                        cleanup_pending=True,
                    )
                outcome_error = _runtime_offboarding_outcome_error(
                    agent_name=record.agent_name,
                    agent_id=record.agent_id,
                    result=result,
                )
                if outcome_error is None:
                    return cancellation_already_observed, None
                if isinstance(outcome_error, RuntimeOffboardingNotPerformedError):
                    return cancellation_already_observed, outcome_error
                return cancellation_already_observed, retained(outcome_error)
            if not isinstance(failure, Exception):
                raise failure
            return cancellation_already_observed, retained(failure)
        try:
            cancelled, failure = await finish()
        except BaseException as error:
            # A refused wait observer is not refusal of the admitted deletion.
            # Keep the exact worker in the existing registry/quarantine owner.
            outcomes = [error]
            if not record.task.done():
                try:
                    self._retain_timed_out_runtime_offboarding(record)
                except BaseException as retention:
                    outcomes.append(retention)
                outcomes.append(retained(
                    RuntimeError("runtime offboarding continues after observation failure"),
                    cleanup_pending=True,
                ))
            cancelled, failure = _contains_lifecycle_cancellation(error), execution_observation_error(*outcomes)
        finally:
            if record.task.done():
                # Completion callback publication itself may have failed.
                self._inflight_runtime_offboardings.pop(id(record.task), None)
        return cancelled, execution_observation_error(record.publication_error, *observations, failure)

    def _retain_quarantined_cleanup(
        self,
        *,
        name: str,
        agent_id: str,
        task: "asyncio.Future[object]",
        runtime_outcome_required: bool = False,
        cancel_remote_work: Optional[Callable[[str], List[str]]] = None,
    ) -> str:
        """Keep one live cleanup task, then collapse it to bounded metadata."""

        if self._quarantined_shutdown_handoffs_sealed:
            raise RuntimeError(
                "cannot retain quarantined cleanup after the terminal manager "
                "drain has been sealed"
        )

        self._next_shutdown_reaper_id += 1
        # Reaper ids are operator-facing retained metadata too.  Put the
        # monotonic discriminator first (so truncation cannot collide) and
        # bound the whole value before it becomes a map key.
        reaper_id = _bounded_shutdown_metadata(
            f"{self._next_shutdown_reaper_id}:{name}"
        )
        record = QuarantinedShutdownReaper(
            reaper_id=reaper_id,
            agent_name=_bounded_shutdown_metadata(name),
            # A full canonical user name is not retained in bounded failure
            # metadata.  Prefix collisions only over-reserve admission, which
            # is fail-closed until acknowledgement.
            canonical_agent_name=_bounded_shutdown_metadata(
                self._canonical_agent_name(name)
            ),
            agent_id=_bounded_shutdown_metadata(agent_id),
            task=task,
            started_monotonic=time.monotonic(),
            runtime_outcome_required=runtime_outcome_required,
            cancel_remote_work=cancel_remote_work,
            release_name=name,
        )
        self._quarantined_shutdown_reapers[reaper_id] = record

        def observe_reaper_completion(task: "asyncio.Future[object]") -> None:
            self._observe_quarantined_cleanup_completion(record, task)

        try:
            task.add_done_callback(observe_reaper_completion)
        except BaseException as error:
            record.publication_error = error
            raise
        finally:
            if task.done():
                self._observe_quarantined_cleanup_completion(record, task)
        return reaper_id

    def _observe_quarantined_cleanup_completion(
        self, record: QuarantinedShutdownReaper, task: "asyncio.Future[object]",
    ) -> None:
        """Harvest the same completed record once, with or without callbacks."""
        if (task is not record.task or not task.done()
            or self._quarantined_shutdown_reapers.get(record.reaper_id) is not record):
            return
        record.completed_monotonic = time.monotonic()
        failure = execution_observation_error(record.publication_error, owned_task_error(task))
        # The offboarding-specific observer may have failed publication.
        # This SAME worker is physically complete; retire its duplicate
        # inflight reference before collapsing quarantine to bounded state.
        self._inflight_runtime_offboardings.pop(id(task), None)
        if failure is not None and is_execution_control_error(failure):
            self._quarantined_shutdown_control = _merge_manager_cleanup_control(
                self._quarantined_shutdown_control, failure,
            )
        if task.cancelled():
            record.failure = "shutdown reaper was cancelled"
        else:
            if failure is None and record.runtime_outcome_required:
                failure = _runtime_offboarding_outcome_error(
                    agent_name=record.agent_name,
                    agent_id=record.agent_id,
                    result=task.result(),
                )
            if failure is not None:
                record.failure = _bounded_shutdown_metadata(
                    f"{public_exception_type_name(failure)}: {failure}"
                )
        # Do not keep a completed Task: it retains coroutine locals and,
        # on failure, the full traceback. Operators still receive a
        # bounded history entry with the safety outcome.
        self._quarantined_shutdown_reapers.pop(record.reaper_id, None)
        history = QuarantinedShutdownHistory(
            reaper_id=record.reaper_id,
            agent_name=record.agent_name,
            canonical_agent_name=record.canonical_agent_name,
            agent_id=record.agent_id,
            started_monotonic=record.started_monotonic,
            completed_monotonic=record.completed_monotonic or time.monotonic(),
            failure=record.failure,
        )
        if history.failure is None:
            self._quarantined_shutdown_history.append(history)
        else:
            self._retain_unsafe_quarantined_history(history)
        if record.failure is None:
            logger.info(
                "Quarantined shutdown reaper %s completed for agent %r",
                record.reaper_id,
                record.agent_name,
            )
        else:
            logger.error(
                "Quarantined shutdown reaper %s remains unsafe for agent %r: %s",
                record.reaper_id,
                record.agent_name,
                record.failure,
            )
        if record.release_name is not None:
            # The quarantine reservation ends here only if the agent's
            # storage has let go; otherwise its retained handle keeps the
            # name until then (#4328).
            self._releases().release_agent_resources(record.release_name)

    def _retain_unsafe_quarantined_history(
        self, history: QuarantinedShutdownHistory,
    ) -> None:
        """Keep one unsafe cleanup outcome until it is acknowledged."""
        self._unsafe_quarantined_shutdown_failures[history.reaper_id] = history
        while (
            len(self._unsafe_quarantined_shutdown_failures)
            > _UNSAFE_QUARANTINED_FAILURE_LIMIT
        ):
            self._unsafe_quarantined_shutdown_failures.pop(
                next(iter(self._unsafe_quarantined_shutdown_failures))
            )
            # The individual record is intentionally discarded to
            # preserve the hard metadata bound.  Keep one aggregate
            # reservation instead of an unbounded set of evicted
            # names; acknowledgement below is the explicit boundary
            # for reopening admission.
            self._unsafe_quarantined_shutdown_failure_overflow_reserved = True
            self._unsafe_quarantined_shutdown_failure_evictions += 1

    def quarantined_shutdowns(self) -> dict[str, dict[str, object]]:
        """Return operational status for cleanup retained after removal.

        This is intentionally metadata-only: it exposes neither the agent's
        storage handle nor a foreign tenant's signal payload, while allowing a
        host operator to distinguish a still-draining reaper from a completed
        or failed one.
        """
        active = {
            reaper_id: {
                "agent_name": record.agent_name,
                "agent_id": record.agent_id,
                "pending": not record.task.done(),
                "started_monotonic": record.started_monotonic,
                "completed_monotonic": record.completed_monotonic,
                "failure": record.failure,
            }
            for reaper_id, record in self._quarantined_shutdown_reapers.items()
        }
        history = {
            record.reaper_id: {
                "agent_name": record.agent_name,
                "agent_id": record.agent_id,
                "pending": False,
                "started_monotonic": record.started_monotonic,
                "completed_monotonic": record.completed_monotonic,
                "failure": record.failure,
            }
            for record in self._quarantined_shutdown_history
        }
        unsafe_failures = {
            record.reaper_id: {
                "agent_name": record.agent_name,
                "agent_id": record.agent_id,
                "pending": False,
                "started_monotonic": record.started_monotonic,
                "completed_monotonic": record.completed_monotonic,
                "failure": record.failure,
            }
            for record in self._unsafe_quarantined_shutdown_failures.values()
        }
        return {**history, **unsafe_failures, **active}

    @property
    def unsafe_quarantined_shutdown_failure_eviction_count(self) -> int:
        """Return unsafe quarantine evictions not yet operator-acknowledged."""

        return (
            self._unsafe_quarantined_shutdown_failure_evictions
            - self._unsafe_quarantined_shutdown_failure_evictions_acknowledged_through
        )

    def acknowledge_unsafe_quarantined_shutdown_failure_evictions(self) -> int:
        """Acknowledge the aggregate evidence for evicted unsafe reapers.

        Individual records remain bounded and require their own acknowledgement.
        An eviction cannot retain its exact record, so this acknowledgement
        clears the single fail-closed overflow reservation for every eviction
        observed through this checkpoint.  Later evictions reserve admission
        again until this method is called again.
        """

        unacknowledged = self.unsafe_quarantined_shutdown_failure_eviction_count
        self._unsafe_quarantined_shutdown_failure_evictions_acknowledged_through = (
            self._unsafe_quarantined_shutdown_failure_evictions
        )
        # Individual evicted records are intentionally not retained.  This
        # explicit aggregate acknowledgement is therefore the remediation
        # boundary for the conservative overflow reservation.
        self._unsafe_quarantined_shutdown_failure_overflow_reserved = False
        return unacknowledged

    def acknowledge_unsafe_quarantined_shutdown_failure(self, reaper_id: str) -> bool:
        """Remove an operator-acknowledged unsafe outcome from bounded history."""

        return self._unsafe_quarantined_shutdown_failures.pop(reaper_id, None) is not None

    def unsafe_removal_budget_release_failures(self) -> dict[str, dict[str, object]]:
        """Return bounded evidence for ordinary refunds that failed after removal.

        A successful ordinary release has no post-removal state to expose. A
        failed one is different: routing may already be withdrawn, so dropping
        the completed task would let a terminal drain falsely certify the
        manager. Keep metadata only until the host operator explicitly
        acknowledges it. Ordinary failures retain no finished Task/traceback;
        native control remains in the existing terminal custody latch and is
        not settled by acknowledgement of this public metadata.
        """

        return {
            record.release_id: {
                "child_name": record.child_name,
                "started_monotonic": record.started_monotonic,
                "completed_monotonic": record.completed_monotonic,
                "failure": record.failure,
            }
            for record in self._unsafe_removal_budget_release_failures.values()
        }

    @property
    def unsafe_removal_budget_release_failure_eviction_count(self) -> int:
        """Return unsafe ordinary-release evictions not yet acknowledged."""

        return (
            self._unsafe_removal_budget_release_failure_evictions
            - self._unsafe_removal_budget_release_failure_evictions_acknowledged_through
        )

    def acknowledge_unsafe_removal_budget_release_failure_evictions(self) -> int:
        """Acknowledge aggregate evidence for evicted ordinary-release failures."""

        unacknowledged = self.unsafe_removal_budget_release_failure_eviction_count
        self._unsafe_removal_budget_release_failure_evictions_acknowledged_through = (
            self._unsafe_removal_budget_release_failure_evictions
        )
        return unacknowledged

    def acknowledge_unsafe_removal_budget_release_failure(self, release_id: str) -> bool:
        """Remove an operator-acknowledged ordinary-release failure record."""

        return (
            self._unsafe_removal_budget_release_failures.pop(release_id, None)
            is not None
        )

    def _removal_budget_release_ids_for_child(self, child_name: str) -> set[str]:
        """Snapshot live or retained ordinary-release evidence for one child.

        This is used only within one ``shutdown_all`` sweep to avoid reporting
        a newly admitted release first through ``attempt_removal`` and then
        again through its retained unsafe metadata.  It intentionally does not
        acknowledge anything: a later drain must still surface the failure.
        """

        release_ids = {
            release_id
            for release_id, record in self._unsafe_removal_budget_release_failures.items()
            if record.child_name == _bounded_shutdown_metadata(child_name)
        }
        active = self._inflight_removal_budget_releases_by_child.get(child_name)
        if active is not None:
            release_ids.add(active.release_id)
        return release_ids

    async def _acquire_manager_lifecycle_lock(
        self, lock, *, name: str, message: str,
        withdrawals: Optional[list[BaseException]] = None,
    ) -> bool:
        """Transfer only an actually acquired lock, retaining its exact Task."""
        from kestrel_sovereign.execution_custody import execution_observation_error

        admission, opening = OwnedTaskAdmission(), None
        observed = withdrawals if withdrawals is not None else []
        try:
            create_owned_task(lock.acquire(), name=name, retain_originals=True, admission=admission)
        except BaseException as error:
            opening = error
        task, transferred = admission.task, False
        def acquired():
            return task is not None and task.done() and owned_task_error(task) is None and task.result() is True
        try:
            cancelled, failure = False, None
            if task is not None:
                cancelled, failure = await await_lifecycle_task_completion(task, withdrawals=observed)
            terminal = execution_observation_error(opening, failure, *(observed if opening is not None or failure is not None else ()))
            if terminal is not None:
                raise _lifecycle_boundary_error(message, terminal)
            if not acquired():
                raise RuntimeError(message)
            transferred = True
            return cancelled
        finally:
            # Validation can itself raise an unexpected BaseException after
            # the physical join. No exceptional exit may strand that lock.
            if not transferred and acquired():
                lock.release()

    async def _set_quarantined_shutdown_handoffs_sealed(
        self, sealed: bool, *, withdrawals: Optional[list[BaseException]] = None,
    ) -> bool:
        """Set the temporary reaper-handoff seal at a drain boundary.

        Quarantined handoffs and ordinary budget-release tasks are both
        admitted while they hold ``_lock``. Waiting for that lock therefore
        makes setting the seal the exact linearization point: cleanup either
        completed admission before the seal and is drained below, or starts
        while sealed and takes the conservative no-removal path. Keep the
        acquisition cancellation-safe so a terminal owner cannot be cancelled
        in the small gap before it owns the state transition.
        """

        cancelled = await self._acquire_manager_lifecycle_lock(
            self._lock,
            name="agent_manager:set_quarantined_shutdown_handoff_seal",
            message="Unable to update quarantined shutdown handoff seal",
            withdrawals=withdrawals,
        )
        try:
            self._quarantined_shutdown_handoffs_sealed = sealed
            if sealed:
                self._quarantined_shutdown_handoffs_open.clear()
            else:
                self._quarantined_shutdown_handoffs_open.set()
        finally:
            self._lock.release()
        return cancelled

    async def _acquire_quarantined_shutdown_drain(
        self, *, withdrawals: Optional[list[BaseException]] = None,
    ) -> bool:
        """Serialize terminal drains despite caller cancellation."""

        return await self._acquire_manager_lifecycle_lock(
            self._quarantined_shutdown_drain_lock,
            name="agent_manager:drain_quarantined_shutdowns",
            message="Unable to acquire quarantined shutdown drain",
            withdrawals=withdrawals,
        )

    async def drain_quarantined_shutdowns(
        self,
        *,
        reported_budget_release_failures: Optional[set[str]] = None,
        withdrawals: Optional[list[BaseException]] = None,
    ) -> bool:
        """Join every active quarantined shutdown before retiring this manager.

        ``remove_agent`` deliberately remains a bounded control-plane operation:
        it can unpublish an agent after handing its exact durable cleanup task to
        quarantine.  A caller that is itself about to retire the *manager* has a
        different responsibility.  It must join those retained tasks before the
        surrounding server can close the event loop or any shared resource they
        still use.  Otherwise a late owner-release transaction can run against
        storage that the next teardown phase has already closed.

        Returns whether this join observed caller cancellation.  Like the other
        lifecycle joins, it still drains every retained reaper first so
        cancellation cannot orphan a SQLite worker or durable runtime owner.
        """

        # This public operation is a terminal lifecycle boundary, not a
        # best-effort status poll.  Serialize the drain and seal it first so a
        # concurrent bounded ``remove_agent`` cannot hand work to a registry
        # this drain has already declared empty.  The seal is released after
        # every attempt: a failure that leaves an agent or a delegated hold
        # retained must remain retryable by a later startup/server shutdown.
        withdrawals = [] if withdrawals is None else withdrawals
        acquired = False
        spawn_failures = []
        try:
            cancelled = await self._acquire_quarantined_shutdown_drain(withdrawals=withdrawals)
            acquired = True
            self._seal_agent_registration_for_shutdown_all()
            spawn_cancelled, spawn_failures = (
                await self._join_admitted_spawn_operations(withdrawals=withdrawals)
            )
            cancelled = cancelled or spawn_cancelled
            result = await self._drain_quarantined_shutdowns_while_locked(
                cancelled=cancelled,
                reported_budget_release_failures=reported_budget_release_failures,
                withdrawals=withdrawals,
            )
            # Releases deferred to a joined reaper's storage can run now (#4328).
            spawn_failures.extend(await self._releases().join_ready_releases())
            _raise_lifecycle_outcomes(
                "One or more admitted spawns or deferred agent releases had "
                "terminal failures",
                spawn_failures,
            )
            return result
        except BaseException as error:
            control = vars(self).get("_quarantined_shutdown_control")
            raise execution_observation_error(control, *spawn_failures, error, *withdrawals)
        finally:
            if acquired:
                self._reopen_agent_registration_after_shutdown_all()
                self._quarantined_shutdown_drain_lock.release()

    def arm_shutdown_remote_work_deadline(self, deadline: Optional[float]) -> None:
        """Set the loop time past which the terminal drain cancels remote work.

        The server arms it from the host shutdown budget before the fleet
        shutdown (#4028), so a quarantined shutdown waiting on an upload that
        takes many minutes cannot hold the lifespan until SIGKILL. ``None``
        restores the unbudgeted drain.
        """
        if deadline is not None and (
            isinstance(deadline, bool)
            or not isinstance(deadline, (int, float))
            or not math.isfinite(deadline)
        ):
            raise ValueError("shutdown remote-work deadline must be finite")
        self._shutdown_remote_work_deadline = deadline

    async def _observe_reaper_within_shutdown_budget(
        self,
        record: QuarantinedShutdownReaper,
        *,
        withdrawals: list[BaseException],
    ) -> bool:
        """Wait for a reaper until the remote-work deadline; True if withdrawn.

        Past the deadline the remote work every quarantined shutdown still
        waits on is cancelled, and the caller then joins the reaper as before:
        its local cleanup (storage close) is never abandoned. Without an armed
        deadline this returns at once.
        """
        deadline = self._shutdown_remote_work_deadline
        if deadline is None or record.task.done():
            return False
        observation = await wait_owned_tasks_until({record.task}, deadline=deadline)
        withdrawal = observation.cancellation
        if withdrawal is not None and all(
            withdrawal is not prior for prior in withdrawals
        ):
            withdrawals.append(withdrawal)
        if not record.task.done():
            self._cancel_remote_work_at_shutdown_budget()
        return withdrawal is not None

    def _cancel_remote_work_at_shutdown_budget(self) -> None:
        """Cancel the remote work of every quarantined shutdown still running."""
        pending = [
            record
            for record in self._quarantined_shutdown_reapers.values()
            if not record.task.done() and not record.remote_work_cancelled
        ]
        if not pending:
            return
        cancelled: list[str] = []
        for record in pending:
            record.remote_work_cancelled = True
            cancelled.extend(
                cancel_remote_work_at_shutdown_budget(
                    record.cancel_remote_work, repr(record.agent_name)
                )
            )
        logger.warning(
            "Host shutdown budget spent while the shutdown of %s was still "
            "running; cancelled its retained remote work (%s) and joining its "
            "local cleanup",
            ", ".join(repr(record.agent_name) for record in pending),
            "; ".join(cancelled) if cancelled else "none was running",
        )

    async def _drain_quarantined_shutdowns_while_locked(
        self,
        *,
        cancelled: bool,
        reported_budget_release_failures: Optional[set[str]],
        withdrawals: Optional[list[BaseException]] = None,
    ) -> bool:
        """Drain terminal cleanup while the caller owns the drain lock."""

        failures: list[Exception] = []
        observed_reapers: set[str] = set()
        observed_runtime_offboardings: set[int] = set()
        observed_cleanup_tasks: set[int] = set()
        observed_budget_releases: set[str] = set()
        refund_withdrawals = [] if withdrawals is None else withdrawals
        join_originals, boundary_errors = [], []
        # ``shutdown_all`` may have already joined and reported a release
        # before this terminal drain gets to its retained unsafe metadata.
        # That evidence must remain for a later drain, but one fleet-shutdown
        # ExceptionGroup must name the release only once.
        reported_budget_release_failures = (
            set()
            if reported_budget_release_failures is None
            else reported_budget_release_failures
        )

        def sanitized_terminal_failure(
            *, owner: str, owner_id: str, failure: BaseException
        ) -> RuntimeError:
            """Describe terminal cleanup without reflecting exception text."""

            failure_type = public_exception_type_name(failure)
            return RuntimeError(
                f"{owner} {owner_id!r} failed ({failure_type}); inspect "
                "server-side lifecycle diagnostics"
            )

        def record_reaper_failure(
            reaper_id: str, failure: BaseException
        ) -> None:
            failures.append(
                sanitized_terminal_failure(
                    owner="Quarantined shutdown reaper",
                    owner_id=reaper_id,
                    failure=failure,
                )
            )

        def record_budget_release_failure(
            release_id: str, failure: BaseException
        ) -> None:
            failures.append(
                sanitized_terminal_failure(
                    owner="Ordinary child budget release",
                    owner_id=release_id,
                    failure=failure,
                )
            )

        def record_retained_failure(*, owner: str, owner_id: str) -> None:
            """Report bounded retained evidence without inventing its type."""

            failures.append(
                RuntimeError(
                    f"{owner} {owner_id!r} retained an unacknowledged cleanup "
                    "failure; inspect server-side lifecycle diagnostics"
                )
            )

        sealed = False
        try:
            cancelled = (
                await self._set_quarantined_shutdown_handoffs_sealed(True, withdrawals=refund_withdrawals)
            ) or cancelled
            sealed = True

            while (
                self._quarantined_shutdown_reapers
                or self._inflight_runtime_offboardings
                or self._inflight_removal_budget_releases
            ):
                records = tuple(self._quarantined_shutdown_reapers.values())
                for record in records:
                    # Completion callbacks remove their record after collapsing it
                    # to bounded history.  A snapshot can therefore include a task
                    # another callback has already retired; it is still the exact
                    # task this manager must observe once.
                    if record.reaper_id in observed_reapers:
                        continue
                    observed_reapers.add(record.reaper_id)
                    observed_cleanup_tasks.add(id(record.task))
                    cancelled = (
                        await self._observe_reaper_within_shutdown_budget(
                            record, withdrawals=refund_withdrawals,
                        )
                    ) or cancelled
                    join_cancelled, failure = await _collect_lifecycle_task_completion(
                        record.task, withdrawals=refund_withdrawals,
                    )
                    if record.publication_error is not None:
                        join_originals.append(record.publication_error)
                    self._observe_quarantined_cleanup_completion(record, record.task)
                    cancelled = cancelled or join_cancelled
                    classified_outcome = False
                    if failure is not None:
                        join_originals.append(failure)
                    if failure is None and record.runtime_outcome_required:
                        failure = _runtime_offboarding_outcome_error(
                            agent_name=record.agent_name,
                            agent_id=record.agent_id,
                            result=record.task.result(),
                        )
                        classified_outcome = failure is not None
                    if failure is not None:
                        if classified_outcome and isinstance(failure, Exception):
                            failures.append(failure)
                        else:
                            record_reaper_failure(record.reaper_id, failure)

                runtime_offboardings = tuple(
                    self._inflight_runtime_offboardings.items()
                )
                for record_key, runtime_offboarding in runtime_offboardings:
                    if record_key in observed_runtime_offboardings:
                        continue
                    observed_runtime_offboardings.add(record_key)
                    if id(runtime_offboarding.task) in observed_cleanup_tasks:
                        continue
                    observed_cleanup_tasks.add(id(runtime_offboarding.task))
                    (
                        join_cancelled,
                        offboarding_failure,
                    ) = await _collect_lifecycle_task_completion(runtime_offboarding.task, withdrawals=refund_withdrawals)
                    cancelled = cancelled or join_cancelled
                    classified_outcome = False
                    if runtime_offboarding.task.done():
                        self._inflight_runtime_offboardings.pop(record_key, None)
                    if runtime_offboarding.publication_error is not None:
                        join_originals.append(runtime_offboarding.publication_error)
                    if offboarding_failure is not None:
                        join_originals.append(offboarding_failure)
                    if offboarding_failure is None:
                        offboarding_failure = _runtime_offboarding_outcome_error(
                            agent_name=runtime_offboarding.agent_name,
                            agent_id=runtime_offboarding.agent_id,
                            result=runtime_offboarding.task.result(),
                        )
                        classified_outcome = offboarding_failure is not None
                    if offboarding_failure is not None:
                        if classified_outcome and isinstance(
                            offboarding_failure, Exception
                        ):
                            failures.append(offboarding_failure)
                        else:
                            failures.append(
                                sanitized_terminal_failure(
                                    owner="Secure runtime offboarding",
                                    owner_id=runtime_offboarding.agent_name,
                                    failure=offboarding_failure,
                                )
                            )

                # A normal DELETE waits for this exact task itself.  It is
                # nevertheless removal-owned as soon as it is admitted, so a
                # concurrent terminal owner must join it after unpublishing
                # has made both the routing and delegated-hold maps empty.
                # These tasks are deliberately separate from quarantine
                # metadata: a successful ordinary release is not a deferred
                # cleanup state that operators need to inspect.
                budget_releases = tuple(self._inflight_removal_budget_releases.values())
                for budget_release in budget_releases:
                    if budget_release.release_id in observed_budget_releases:
                        continue
                    observed_budget_releases.add(budget_release.release_id)
                    join_cancelled, release_failure = await _collect_lifecycle_task_completion(
                        budget_release.task, withdrawals=refund_withdrawals,
                    )
                    self._observe_budget_release_completion(budget_release, budget_release.task)
                    cancelled = cancelled or join_cancelled
                    if release_failure is not None:
                        join_originals.append(release_failure)
                    if (
                        release_failure is not None
                        and budget_release.release_id
                        not in reported_budget_release_failures
                    ):
                        record_budget_release_failure(
                            budget_release.release_id,
                            release_failure,
                        )

                # A terminal task's done callback is responsible for dropping its
                # live task reference.  Yield once so a task which completed before
                # this join started cannot keep the loop spinning on stale active
                # metadata.  Use the same cancellation-safe join contract here:
                # a second cancellation must not interrupt this manager between
                # observing a reaper and its callback retiring the live task.
                callback_yield = asyncio.create_task(asyncio.sleep(0))
                yield_cancelled, yield_failure = await _collect_lifecycle_task_completion(
                    callback_yield, withdrawals=refund_withdrawals,
                )
                cancelled = cancelled or yield_cancelled
                if yield_failure is not None:
                    raise _lifecycle_boundary_error(
                        "Unable to retire completed quarantined shutdown metadata", yield_failure,
                    )

            # A task can finish (and its callback can collapse it to unsafe
            # metadata) before this drain gets its first registry snapshot.  That
            # outcome is still unresolved terminal cleanup, so surface every
            # unacknowledged failure exactly once alongside failures observed live.
            for reaper_id, record in self._unsafe_quarantined_shutdown_failures.items():
                if reaper_id not in observed_reapers:
                    record_retained_failure(
                        owner="Quarantined shutdown reaper",
                        owner_id=reaper_id,
                    )

            # An ordinary release may fail before this drain acquires the
            # manager lock. Its completion callback then drops the live task,
            # so retained bounded evidence is the only way to prevent the
            # terminal boundary from falsely succeeding.
            for (
                release_id,
                record,
            ) in self._unsafe_removal_budget_release_failures.items():
                if (
                    release_id not in observed_budget_releases
                    and release_id not in reported_budget_release_failures
                ):
                    record_retained_failure(
                        owner="Ordinary child budget release",
                        owner_id=release_id,
                    )

            # A direct ``terminate_child`` retains its parent edge while a
            # bounded DELETE has handed cleanup to quarantine.  The terminal
            # drain has sealed new handoffs and joined every retained task, so
            # reconcile only now: a failed refund has restored its hold and an
            # unsafe reaper still reserves the name, while a successful refund
            # can finally release the mandate and spawn-cap edge.
            reconciliation = asyncio.create_task(
                self._prune_all_fully_removed_child_tracking(),
                name="agent_manager:reconcile_completed_child_terminations",
            )
            reconciliation_cancelled, reconciliation_failure = (
                await _collect_lifecycle_task_completion(reconciliation, withdrawals=refund_withdrawals)
            )
            cancelled = cancelled or reconciliation_cancelled
            if reconciliation_failure is not None:
                raise _lifecycle_boundary_error(
                    "Unable to reconcile completed child terminations", reconciliation_failure,
                )

            # Eviction never acknowledges an unsafe result.  The retained
            # metadata is intentionally bounded, so preserve the loss as an
            # aggregate terminal failure rather than letting 129+ failures be
            # hidden after every surviving record is acknowledged.
            evictions = self.unsafe_quarantined_shutdown_failure_eviction_count
            if evictions:
                failures.append(
                    RuntimeError(
                        f"{evictions} unsafe quarantined shutdown failure "
                        "record(s) were evicted before acknowledgement"
                    )
                )

            budget_release_evictions = (
                self.unsafe_removal_budget_release_failure_eviction_count
            )
            if budget_release_evictions:
                failures.append(
                    RuntimeError(
                        f"{budget_release_evictions} unsafe ordinary budget "
                        "release failure record(s) were evicted before acknowledgement"
                    )
                )
        except BaseException as error:
            boundary_errors.append(error)
        finally:
            if sealed:
                try:
                    cancelled = (
                        await self._set_quarantined_shutdown_handoffs_sealed(False, withdrawals=refund_withdrawals)
                    ) or cancelled
                except BaseException as error:
                    boundary_errors.append(error)

        # Preserve both cancellation and every sanitized cleanup failure after
        # all owned work has settled. A BaseExceptionGroup is required because
        # asyncio cancellation is a BaseException; putting it in an
        # ExceptionGroup raises TypeError and loses the failures already
        # collected. A successful join retains the established ``True`` return
        # value so callers can choose when to re-raise cancellation themselves.
        control = vars(self).get("_quarantined_shutdown_control")
        if any(not _is_lifecycle_terminal_outcome(error)
               for error in (*join_originals, *boundary_errors)):
            # Independent joins finish before process-control propagation, but
            # sanitizing diagnostics must not demote the original control.
            raise execution_observation_error(
                control, *join_originals, *boundary_errors, *refund_withdrawals, *failures,
            )
        if any(is_execution_control_error(error) for error in (control, *join_originals, *boundary_errors)):
            raise execution_finite_error(
                control, *join_originals, *boundary_errors, *refund_withdrawals, *failures,
            )
        _raise_lifecycle_outcomes("Quarantined shutdown boundary failed", boundary_errors)
        if refund_withdrawals and failures:
            raise BaseExceptionGroup(
                "Quarantined shutdown drain observed cancellation and failures",
                [*refund_withdrawals, *failures],
            )
        if failures:
            raise ExceptionGroup(
                "One or more quarantined shutdown reapers or ordinary budget "
                "releases failed",
                failures,
            )
        return cancelled

    async def _remove_agent_without_scheduler_lifecycle(
        self,
        name: str,
        *,
        offboard_runtime: bool,
        pending_offboarding: list[InflightRuntimeOffboarding],
        offboarding_admission: Optional[RuntimeOffboardingAdmission],
        allow_stopped_persistent_descendants: bool = False,
    ) -> bool:
        """Shutdown and remove an agent with an explicit state-retention policy.

        Returns:
            True if agent was found and removed.
        """
        # A manager that is inside its terminal drain cannot safely accept a
        # new bounded handoff. Refuse promptly rather than extending a
        # single-agent DELETE into an unbounded join or letting the current
        # drain return without observing the new reaper.
        async with self._lock:
            if self._quarantined_shutdown_handoffs_sealed:
                logger.warning(
                    "Refusing removal of agent %r after terminal manager shutdown "
                    "handoffs were sealed",
                    name,
                )
                return False

        # Refuse to remove an agent that still has budgeted descendants (#2113):
        # remove_agent is a single-agent primitive, so releasing this agent's hold
        # while a budgeted grandchild still holds from its (about-to-be-removed)
        # wallet would strand the grandchild's unspent budget on its later
        # release. Such teardown must go through terminate_child, which cascades
        # and releases nested budgets leaf-first. terminate_child/shutdown_all
        # remove descendants BEFORE the parent, so they never trip this.
        _published_name, published = self._published_agent_binding(name)
        self._refuse_creditor_with_open_obligations(
            name,
            (_loaded_agent_did(published) if published is not None else None)
            or self._budgeted_child_agent_id(name),
        )
        if self._has_budgeted_descendants(name):
            raise ValueError(
                f"Cannot remove '{name}' directly: it has budgeted child agents. "
                f"Use terminate_child, which cascades and releases nested budgets "
                f"leaf-first (#2113)."
            )
        if await self._has_authoritative_descendants_under_lease(
            name,
            allow_stopped_persistent=allow_stopped_persistent_descendants,
        ):
            raise ValueError(
                f"Cannot remove '{name}' directly: it has signed child agents. "
                "Use terminate_child, which removes durable descendants before "
                "their authority parent."
            )

        # A spawn can reserve a delegated hold before its agent is published.
        # There is no process to stop in that state, but a DELETE/shutdown must
        # still refund the hold.  Treat it as a completed removal rather than
        # silently retaining money because there is no routing entry.
        ordinary_budget_release: Optional[InflightRemovalBudgetRelease] = None
        removal_withdrawals: list[BaseException] = []
        try:
            handoff_offboarding_pending: Optional[
                RuntimeOffboardingRetainedError
            ] = None
            unpublished_offboarding_failure: Optional[
                RuntimeOffboardingRetainedError
            ] = None
            async with self._lock:
                if self._quarantined_shutdown_handoffs_sealed:
                    logger.warning(
                        "Refusing removal of agent %r after terminal manager shutdown "
                        "handoffs were sealed",
                        name,
                    )
                    return False
                if name not in self._agents and self._releases().deferred(name):
                    # Already stopped; what is left of it is registered on its
                    # storage handle and runs once that lets go (#4328).
                    raise ValueError(
                        f"Agent '{name}' is stopped, but its resources are not "
                        "yet released: its storage is still retiring."
                    )
                unpublished_hold = name not in self._agents and name in self._child_budgets
                if unpublished_hold:
                    unpublished_agent_id = self._budgeted_child_agent_id(name)
                    if offboard_runtime:
                        unpublished_config = self._created_configs.get(name)
                        hosted_factory = self._hosted_agent_runtime_factory_configured(
                            os.environ.get("KESTREL_DB_BACKEND", "sqlite"),
                            os.environ.get("KESTREL_DATABASE_URL"),
                        )
                        if unpublished_agent_id is None or (
                            hosted_factory and unpublished_config is None
                        ):
                            unpublished_offboarding_failure = (
                                RuntimeOffboardingRetainedError(
                                    agent_name=name,
                                    agent_id="<unknown>",
                                    runtime_path=None,
                                    cause=RuntimeError(
                                        "unpublished child identity is unavailable"
                                    ),
                                )
                            )
                        else:
                            pending_offboarding.append(
                                self._start_agent_runtime_offboarding_identity(
                                    name=name,
                                    agent_id=unpublished_agent_id,
                                    config=unpublished_config,
                                    retire_persistent_registration=(
                                        offboarding_admission is not None
                                        or self._has_exact_persistent_spawn_registration(
                                            name,
                                            unpublished_agent_id,
                                        )
                                    ),
                                )
                            )
                    ordinary_budget_release = self._admit_child_budget_release(
                        name, agent_id=unpublished_agent_id,
                    )
            if unpublished_hold:
                release_failure = None
                try:
                    release_cancelled = (
                        await self._await_child_budget_release_cancellation_safe(
                            ordinary_budget_release.task, withdrawals=removal_withdrawals,
                        )
                        if ordinary_budget_release is not None
                        else False
                    )
                except BaseException as error:
                    if not _is_lifecycle_terminal_outcome(error):
                        raise
                    release_failure = error
                    release_cancelled = _contains_lifecycle_cancellation(error)
                reconciliation_cancelled = False
                reconciliation_failure = None
                reconciliation_withdrawals = removal_withdrawals
                try:
                    reconciliation_cancelled = await self._reconcile_fully_removed_child_tracking(
                        withdrawals=reconciliation_withdrawals,
                    )
                except BaseException as error:
                    if not _is_lifecycle_terminal_outcome(error):
                        raise
                    reconciliation_failure = error
                terminal = execution_finite_error(
                    release_failure, reconciliation_failure,
                    unpublished_offboarding_failure, *reconciliation_withdrawals,
                    retain_originals=True,
                    prefer_cancellation=True, isolate_control_originals=True,
                )
                if terminal is not None:
                    raise terminal
                if release_cancelled or reconciliation_cancelled:
                    raise asyncio.CancelledError()
                return True

            async with self._lock:
                if self._quarantined_shutdown_handoffs_sealed:
                    logger.warning(
                        "Refusing removal of agent %r after terminal manager shutdown "
                        "handoffs were sealed",
                        name,
                    )
                    return False
                agent = self._agents.get(name)
                if agent is None:
                    return False

                # Retirement begins before task admission or arbitrary cleanup.
                # Public routing and hosted protocol authority must stay denied
                # even if shutdown cannot admit its original closer. Private
                # lifecycle maps retain this exact owner for cleanup.
                self._fence_agent_route(name, agent)

                # ``wait_for(agent.shutdown())`` loses the actual task on timeout
                # and on cancellation.  KestrelAgent deliberately runs its
                # cancellation tail before re-raising, so that task is the primary
                # evidence that cleanup is terminal even when no deferred
                # continuation was necessary.
                shutdown_task = asyncio.create_task(
                    agent.shutdown(), name=f"agent_shutdown:{name}"
                )
                # Retained before any release of this agent is admitted; the
                # manager keeps only this handle once it lets the agent go.
                self._retain_agent_storage(name, agent, shutdown=shutdown_task)
                shutdown_task.add_done_callback(owned_task_error)
                caller_cancelled = False
                shutdown_timed_out = False
                shutdown_handed_off = False
                budget_handed_off = False
                ordinary_budget_release = None
                try:
                    await asyncio.wait_for(
                        asyncio.shield(shutdown_task), timeout=SHUTDOWN_TIMEOUT
                    )
                except asyncio.CancelledError as withdrawal:
                    caller_cancelled = asyncio.current_task().cancelling() > 0
                    if caller_cancelled:
                        removal_withdrawals.append(withdrawal)
                    if not shutdown_task.done():
                        shutdown_task.cancel()
                    shutdown_handed_off = self._handoff_shutdown_to_quarantined_reaper(
                        name=name,
                        agent=agent,
                        shutdown_task=shutdown_task,
                        offboard_runtime=offboard_runtime,
                        retire_persistent_registration=(
                            offboarding_admission is not None
                            or self._has_exact_persistent_spawn_registration(
                                name,
                                _loaded_agent_did(agent),
                            )
                        ),
                    )
                    if (
                        shutdown_handed_off
                        and offboard_runtime
                        and offboarding_admission is not None
                    ):
                        offboarding_admission.started = True
                    if shutdown_handed_off and offboard_runtime:
                        handoff_offboarding_pending = RuntimeOffboardingRetainedError(
                            agent_name=name,
                            agent_id=_loaded_agent_did(agent) or "<unknown>",
                            runtime_path=_agent_runtime_path(agent),
                            cause=RuntimeError(
                                "runtime offboarding is owned by quarantined shutdown"
                            ),
                            cleanup_pending=True,
                        )
                    if shutdown_handed_off:
                        logger.warning(
                            "Agent '%s' shutdown was cancelled; durable cleanup is "
                            "quarantined while control-plane removal continues.",
                            name,
                        )
                    else:
                        logger.warning(
                            "Agent '%s' shutdown was cancelled; joining its actual "
                            "shutdown task and durable cleanup before unpublishing.",
                            name,
                        )
                except asyncio.TimeoutError:
                    shutdown_timed_out = True
                    shutdown_task.cancel()
                    shutdown_handed_off = self._handoff_shutdown_to_quarantined_reaper(
                        name=name,
                        agent=agent,
                        shutdown_task=shutdown_task,
                        offboard_runtime=offboard_runtime,
                        retire_persistent_registration=(
                            offboarding_admission is not None
                            or self._has_exact_persistent_spawn_registration(
                                name,
                                _loaded_agent_did(agent),
                            )
                        ),
                    )
                    if (
                        shutdown_handed_off
                        and offboard_runtime
                        and offboarding_admission is not None
                    ):
                        offboarding_admission.started = True
                    if shutdown_handed_off and offboard_runtime:
                        handoff_offboarding_pending = RuntimeOffboardingRetainedError(
                            agent_name=name,
                            agent_id=_loaded_agent_did(agent) or "<unknown>",
                            runtime_path=_agent_runtime_path(agent),
                            cause=TimeoutError(
                                "runtime offboarding awaits quarantined shutdown"
                            ),
                            cleanup_pending=True,
                        )
                    if shutdown_handed_off:
                        logger.warning(
                            "Agent '%s' exceeded its shutdown bound; durable cleanup "
                            "is quarantined while control-plane removal continues.",
                            name,
                        )
                    else:
                        logger.warning(
                            "Agent '%s' shutdown timed out; joining its actual "
                            "shutdown task before deciding removal.",
                            name,
                        )
                except BaseException as exc:
                    # A normal shutdown error has no general proof that the agent
                    # reached its cancellation tail.  Keep the historical safe
                    # behaviour for that case; timeouts/cancellation are handled
                    # below by joining the task that did run the tail.
                    logger.warning(
                        "Agent '%s' shutdown failed; retaining it until cleanup "
                        "can be confirmed: %s",
                        name,
                        exc,
                        exc_info=True,
                    )
                    try:
                        await await_agent_shutdown_completion(
                            agent, prior_error=exc, withdrawals=removal_withdrawals,
                        )
                    except BaseException as terminal:
                        if is_execution_control_error(terminal) or not isinstance(terminal, Exception):
                            raise
                        if removal_withdrawals:
                            raise execution_finite_error(
                                terminal, *removal_withdrawals, retain_originals=True,
                                prefer_cancellation=True, isolate_control_originals=True,
                            )
                    return False

                if not shutdown_handed_off:
                    (
                        join_cancelled,
                        shutdown_failure,
                    ) = await await_lifecycle_task_completion(
                        shutdown_task, withdrawals=removal_withdrawals,
                    )
                    caller_cancelled = caller_cancelled or join_cancelled
                    try:
                        caller_cancelled = await await_agent_shutdown_completion(
                            agent, prior_error=shutdown_failure,
                            withdrawals=removal_withdrawals,
                        ) or caller_cancelled
                    except BaseException as terminal:
                        if is_execution_control_error(terminal) or not isinstance(terminal, Exception):
                            raise
                        if removal_withdrawals:
                            raise execution_finite_error(
                                terminal, *removal_withdrawals, retain_originals=True,
                                prefer_cancellation=True, isolate_control_originals=True,
                            )
                        logger.warning(
                            "Agent '%s' shutdown task failed; retaining it until "
                            "cleanup can be confirmed: %s",
                            name,
                            terminal,
                            exc_info=(
                                type(terminal),
                                terminal,
                                terminal.__traceback__,
                            ),
                        )
                        return False
                    if shutdown_timed_out and shutdown_failure is None:
                        logger.warning(
                            "Agent '%s' exceeded its shutdown budget but completed "
                            "while being joined; continuing durable cleanup.",
                            name,
                        )

                    # A tail that spent its dispatcher guard continues in the
                    # agent-owned completion task.  Do not unpublish the agent or
                    # release its delegated budget until that task has released the
                    # owner and closed storage. Legacy lifecycle implementations
                    # remain on this conservative path; KestrelAgent's explicit
                    # handoff contract above is what permits bounded removal.
                    if offboard_runtime:
                        # Admit the destructive worker while the manager lock still
                        # linearizes this removal, but never await filesystem I/O
                        # here. The public wrapper joins it only after scheduler,
                        # A2A, and manager lifecycle locks have all been released.
                        pending_offboarding.append(
                            self._start_agent_runtime_offboarding(
                                name=name,
                                agent=agent,
                                retire_persistent_registration=(
                                    offboarding_admission is not None
                                    or self._has_exact_persistent_spawn_registration(
                                        name,
                                        _loaded_agent_did(agent),
                                    )
                                ),
                            )
                        )

                # Successful shutdown always withdraws routing. Requested
                # offboarding may have completed, failed with retained state, or
                # been handed to an explicit reaper; none of those states permits
                # republishing a process whose shutdown already completed.
                self._agents.pop(name, None)
                self._agent_names.pop(agent.agent_id, None)
                self._clear_withdrawn_agent_route_fence(name, agent)
                self._non_governing_spawn_lineage.difference_update(
                    _loaded_agent_bound_dids(agent)
                )
                self._revoke_a2a_hosted_policy(agent)
                if vars(agent).get("_agent_manager") is self:
                    agent._agent_manager = None
                if shutdown_handed_off:
                    # Keep both quarantine handoffs under the same lock that
                    # linearizes terminal sealing.  This synchronous fence is
                    # still immediately after routing withdrawal, as before.
                    budget_handed_off = (
                        self._handoff_child_budget_release_to_quarantined_reaper(
                            name, agent_id=_loaded_agent_did(agent) or "<unknown>"
                        )
                    )
                if not budget_handed_off:
                    # Admission is deliberately before we release ``_lock``. A
                    # terminal drain that follows routing withdrawal can then
                    # either observe this exact ordinary release or seal before a
                    # removal begins; it can never see both routing and the hold
                    # gone while this task is still unowned. While the agent's
                    # storage is still retiring it is deferred to its handle.
                    ordinary_budget_release = self._admit_child_budget_release(
                        name, agent_id=_loaded_agent_did(agent),
                    )
                logger.info(f"Agent '{name}' shut down")

            # Release THIS agent's own budget hold AFTER it is stopped (#2113):
            # releasing before shutdown would let a still-running child spend
            # already-refunded funds. remove_agent is a SINGLE-AGENT primitive — it
            # does not cascade. Budgeted subtrees are torn down via terminate_child
            # (cascade) or shutdown_all (leaf-first), which release nested holds in
            # the correct order; directly remove_agent-ing a budgeted PARENT is not a
            # supported budget teardown (folded into #2348 with reload durability).
            # Idempotent — a no-op when those paths already released this entry.
            # The routing entry is gone, so this release is now the last mutation
            # required for removal.  Retain its task through repeated cancellation
            # before propagating cancellation to the caller; otherwise a closed
            # child can strand its delegated hold.
            # The shutdown reaper proves the agent's durable owner/storage are
            # retained, but a still-running cognition can also be blocked inside
            # DelegatedWallet.spend(). In that case the budget handoff above keeps
            # DELETE bounded. Otherwise this is the same ordinary stop-then-
            # release task DELETE has always joined, now admitted early enough for
            # a terminal manager drain to join it too.
            release_cancelled = False
            release_failure: Optional[BaseException] = None
            release_withdrawal: Optional[asyncio.CancelledError] = None
            if ordinary_budget_release is not None:
                try:
                    release_cancelled = (
                        await self._await_child_budget_release_cancellation_safe(
                            ordinary_budget_release.task, withdrawals=removal_withdrawals,
                        )
                    )
                except BaseException as exc:
                    if not _is_lifecycle_terminal_outcome(exc):
                        raise
                    # The task completion callback has already retained bounded
                    # unsafe-refund evidence. Continue reconciliation so a runtime
                    # offboarding failure cannot be hidden by this independent
                    # budget failure, then surface both below.
                    if isinstance(exc, asyncio.CancelledError) and not is_execution_control_error(exc):
                        release_withdrawal = exc
                    else:
                        release_failure = exc
                    release_cancelled = _contains_lifecycle_cancellation(exc)
            # Direct DELETE is also a supported child-removal path. Reconcile its
            # parent edge before releasing the same A2A lifecycle boundary used by
            # name admission. Quarantined cleanup remains reserved because the
            # pruning predicate treats its live reaper as authoritative ownership.
            reconciliation_cancelled = False
            reconciliation_failure = None
            reconciliation_withdrawals = removal_withdrawals
            try:
                reconciliation_cancelled = await self._reconcile_fully_removed_child_tracking(
                    withdrawals=reconciliation_withdrawals,
                )
            except BaseException as error:
                if not _is_lifecycle_terminal_outcome(error):
                    raise
                reconciliation_failure = error
            removal_cancelled = (
                caller_cancelled or release_cancelled or reconciliation_cancelled
            )
            terminal_outcomes: list[BaseException] = []
            if removal_cancelled and not reconciliation_withdrawals:
                terminal_outcomes.append(release_withdrawal or asyncio.CancelledError())
            elif release_withdrawal is not None:
                terminal_outcomes.append(release_withdrawal)
            terminal_outcomes.extend(reconciliation_withdrawals)
            if release_failure is not None:
                terminal_outcomes.append(release_failure)
            if reconciliation_failure is not None:
                terminal_outcomes.append(reconciliation_failure)
            if handoff_offboarding_pending is not None:
                terminal_outcomes.append(handoff_offboarding_pending)
            if reconciliation_withdrawals:
                terminal = execution_finite_error(
                    *terminal_outcomes, retain_originals=True,
                    prefer_cancellation=True, isolate_control_originals=True,
                )
                if terminal is not None:
                    raise terminal
            _raise_lifecycle_outcomes(
                f"Agent {name!r} removal had terminal budget outcomes",
                terminal_outcomes,
            )
            return True
        except BaseException as error:
            # Every exceptional exit after captured withdrawal belongs to the
            # SAME finite removal observer, including later admission refusal.
            # Never attach caller-private cancellation to the shared latch.
            if removal_withdrawals:
                raise execution_finite_error(
                    error, *removal_withdrawals, retain_originals=True,
                    prefer_cancellation=True, isolate_control_originals=True,
                )
            raise

    def _allocate_port(self) -> int:
        """Pick the first FREE in-range agent port and reserve it.

        Reservations cover configured agents, the host itself, and every
        prior runtime allocation — and are never released (an unloaded
        agent's port stays reserved, the #1729 guarantee). Scanning instead
        of incrementing means a high host port can't starve the range.
        """
        candidate = self._port_scan_start
        while candidate in self._reserved_ports:
            candidate += 1
            if candidate > 65535:
                raise ValueError("No free agent ports remain in 8801-65535.")
        self._reserved_ports.add(candidate)
        return candidate

    def _data_key_custody_conflict(self) -> Optional[str]:
        """Return a custody-conflict message if the process ``KESTREL_DATA_KEY``
        disagrees with the one persisted in the resolved home ``.env`` (#2468).

        Reuses the setup path's resolver so runtime inception enforces the same
        contract: encrypting a new identity with a key the home ``.env`` does not
        persist would brick that agent on the next boot. Returns ``None`` when
        custody is coherent (matching keys, only-persisted, or only-exported).
        Best-effort: never raises — a resolver/import failure must not block the
        running fleet, only a *positive* conflict does.
        """
        try:
            from kestrel_sovereign.setup.steps.keys import (
                DATA_KEY_ENV,
                read_persisted_data_key,
                resolve_data_key_authority,
            )

            # Read the *same* ``.env`` whose ``KESTREL_DATA_KEY`` actually
            # seeded ``os.environ`` at boot. ``server.py`` loads the resolved
            # project home first (``override=False`` → wins), then CWD only to
            # fill gaps. ``_base_data_dir`` is hard-wired to ``Path.cwd()``, so
            # comparing against it would diverge whenever ``kestrel start`` is
            # launched from a source checkout under an explicit ``KESTREL_HOME``
            # — producing a false conflict (or missing a real one) (#2468).
            try:
                from kestrel_sovereign.paths import project_dir as _resolve_project_dir

                env_path = _resolve_project_dir() / ".env"
            except Exception:
                env_path = self._base_data_dir / ".env"
            persisted = read_persisted_data_key(env_path)
            exported = os.environ.get(DATA_KEY_ENV)
            _, conflict = resolve_data_key_authority(
                persisted, exported, env_name=env_path.name
            )
            return conflict
        except Exception:
            return None

    async def create_agent(
        self,
        name: str,
        parent_did: str = None,
        features: Optional[List[str]] = None,
        mandate: Optional[SpawnMandate] = None,
    ) -> KestrelAgent:
        """Create a new agent via inception and load it.

        Runs the inception service to generate a new DID and database,
        then loads the agent into the manager.

        Args:
            name: Name for the new agent (used as directory name and routing key).
            parent_did: Optional DID of parent agent for delegation chain.
            features: Optional allowlist of feature class names the agent may
                load. ``None`` loads all discovered features (backward
                compatible); a list restricts loading to those class names
                (mandatory features are always loaded regardless). Threaded
                into the agent's ``LocalAgentConfig`` so the restriction
                actually reaches ``load_agent`` / ``discover_features`` (#1946).
            mandate: Optional SpawnMandate authorizing a spawned child. It is
                accepted only inside the manager-owned ``spawn_agent``
                operation, which signs and promotes the final child-DID receipt
                before publication. Direct callers must use ``spawn_agent``.

        Returns:
            The newly created and initialized KestrelAgent.

        Raises:
            ValueError: If an agent with this name already exists or inception fails.
        """
        admission, owns_admission = await self._admit_agent_operation(
            name, kind="create"
        )
        creation_failure: BaseException | None = None
        try:
            if mandate is not None and admission.kind not in {
                "spawn",
                "direct-spawn-test",
            }:
                raise ValueError(
                    "Direct create_agent cannot accept a spawn mandate; use "
                    "spawn_agent so the parent signs the final child-DID receipt"
                )
            # Custody guard (#2468): runtime inception (POST /api/agents,
            # spawned children) reaches ``create_kestrel_identity_async``
            # without the setup resolver, so verify — through the *same*
            # resolver setup uses — that the KESTREL_DATA_KEY this process
            # would encrypt with matches the one persisted in the resolved home
            # ``.env``. Refuse a split brain before any identity is written.
            custody_conflict = self._data_key_custody_conflict()
            if custody_conflict:
                raise ValueError(custody_conflict)

            # Allocate the port BEFORE inception: failing allocation afterward
            # would leave an orphaned identity directory.
            port = self._allocate_port()

            config = LocalAgentConfig(
                data_dir=Path("agent_data") / name,
                port=port,
                autostart=True,
                features=features,
            )
            try:
                # Endpoint model validation has no target-runtime path context.
                # Guard this exact candidate before mkdir/inception can write
                # agent-owned state over the host's sovereign Hold custody.
                MultiAgentConfig.validate_local_agent_host_custody(
                    name,
                    config,
                    base_dir=self._base_data_dir,
                    runtime_env=self._startup_runtime_env,
                )
            except Exception:
                self._reserved_ports.discard(port)
                raise
            admission.spawn_candidate_config = config.model_copy(deep=True)
            agent_dir = self._base_data_dir / "agent_data" / name

            # A child database becomes eligible for config-less auto-discovery
            # as soon as inception writes it, before the child's final DID is
            # available for signing. Persist a slot-level restart denial first;
            # the prepublication callback atomically promotes it to the final
            # signed witness. Cancellation deliberately retains this denial
            # because inception may already have committed durable identity.
            if mandate is not None:
                # A valid cold identity in this slot predates this admission.
                # Reject it before reserving capacity: an inception
                # FileExistsError cannot distinguish that old tenant from a
                # partial birth by this attempt after the fact.
                identity_db = agent_dir / "kestrel_prime.db"
                if _identity_anchor_birth_status(identity_db) is True:
                    self._reserved_ports.discard(port)
                    raise ValueError(
                        f"Agent data slot for {name!r} already contains an "
                        "agent identity"
                    )
                try:
                    pending = self._spawn_authority_registry.reserve_pending(
                        child_name=name,
                        parent_did=mandate.parent_did,
                        mandate=mandate,
                        config=config,
                        max_authority_slots=self._max_spawned_agents,
                    )
                except Exception:
                    self._reserved_ports.discard(port)
                    raise
                admission.spawn_authority_pending_id = pending.reservation_id

            try:
                from kestrel_sovereign.inception_service import (
                    create_kestrel_identity_async,
                )

                agent_dir.mkdir(parents=True, exist_ok=True)
            except BaseException as pre_inception_failure:
                cleanup_failure: BaseException | None = None
                pending_id = admission.spawn_authority_pending_id
                if pending_id is not None:
                    try:
                        self._spawn_authority_registry.withdraw_pending(
                            reservation_id=pending_id,
                            child_name=name,
                        )
                        admission.spawn_authority_pending_id = None
                    except BaseException as error:
                        cleanup_failure = error
                self._reserved_ports.discard(port)
                if cleanup_failure is not None:
                    _raise_lifecycle_outcomes(
                        "Pre-inception setup and pending authority rollback failed",
                        [pre_inception_failure, cleanup_failure],
                    )
                raise

            try:
                await create_kestrel_identity_async(
                    output_dir=str(agent_dir),
                    agent_name=name,
                    parent_did=parent_did,
                    spawn_mandate=mandate,
                )
            except BaseException as error:
                # Inception removes the SQLite file when its guarded mint phases
                # fail cleanly. Release the pending denial only with that
                # positive evidence. Later failures can occur after the atomic
                # identity graph commit, so a remaining database is ambiguous
                # and stays denied just like cancellation/process death.
                pending_id = admission.spawn_authority_pending_id
                identity_db = agent_dir / "kestrel_prime.db"
                identity_birth_absent = False
                try:
                    identity_db.stat()
                except FileNotFoundError:
                    identity_birth_absent = True
                except OSError as inspection_error:
                    # ``Path.exists()`` would collapse this uncertainty into
                    # absence and withdraw the only restart denial.  Retain the
                    # reservation until recovery can prove that no DB exists.
                    logger.warning(
                        "Could not prove failed inception for %r stopped before "
                        "identity birth; retaining pending authority: %s",
                        name,
                        inspection_error,
                    )
                try:
                    if pending_id is not None and identity_birth_absent:
                        self._spawn_authority_registry.withdraw_pending(
                            reservation_id=pending_id,
                            child_name=name,
                        )
                        admission.spawn_authority_pending_id = None
                    elif pending_id is not None:
                        # Retain ambiguous birth denial, but retire this
                        # producer's liveness lock for durable reconciliation.
                        self._spawn_authority_registry.release_pending_producer(
                            reservation_id=pending_id,
                        )
                except BaseException as cleanup_failure:
                    _raise_lifecycle_outcomes(
                        "Inception and pending authority rollback failed",
                        [error, cleanup_failure],
                    )
                finally:
                    self._reserved_ports.discard(port)
                if not isinstance(error, Exception) or is_execution_control_error(error):
                    raise
                raise ValueError(f"Inception failed for '{name}': {error}") from error
            agent = await self.load_agent(name, config)
            # Retain only an actually published configuration for the endpoint
            # persistence handoff.  A stale pre-shutdown operation must not
            # leave an in-memory config which a later request could persist.
            self._created_configs[name] = config
            return agent
        except BaseException as error:
            creation_failure = error
            raise
        finally:
            if owns_admission:
                try:
                    release_cancelled = await self._release_agent_operations([admission])
                except BaseException as release_failure:
                    terminal = execution_finite_error(creation_failure, release_failure,
                        retain_originals=True, isolate_control_originals=True)
                    raise terminal
                # ``load_agent`` records publication on this outer admission,
                # even when create owns it through the nested call. Do not
                # turn that committed create into a false cancellation while
                # merely retiring its now-terminal admission.
                if release_cancelled and not admission.published:
                    raise execution_finite_error(creation_failure, release_cancelled,
                        retain_originals=True, prefer_cancellation=True,
                        isolate_control_originals=True)

    def _parent_feature_names(self, parent_agent: KestrelAgent) -> set[str]:
        """Feature class names available to the parent — the ceiling a child's
        ``features_allowed`` may not exceed."""
        features = getattr(parent_agent, "features", None) or {}
        try:
            return {
                type(feat).__name__ if not isinstance(key, str) else key
                for key, feat in features.items()
            }
        except AttributeError:
            return set()

    def _validate_mandate_subset(
        self, parent_agent: KestrelAgent, mandate: SpawnMandate
    ) -> None:
        """Refuse a mandate that grants the child MORE than the parent (F277).

        Uses the shared ``ScopedConstitution`` narrowing rules so this consumer
        cannot drift from the spawn-constraint contract: a child's
        ``features_allowed`` must be a subset of the parent's features, and its
        ``additional_constraints`` must be restrictions (never
        ``grant_features`` / ``override_constitution`` / ``remove_restrictions``).
        """
        from kestrel_sovereign.spawn.scoped_constitution import ScopedConstitution

        scoped = ScopedConstitution(
            base_constitution="",
            additional_constraints=getattr(mandate, "additional_constraints", {}) or {},
            features_allowed=list(getattr(mandate, "features_allowed", []) or []),
            parent_features=self._parent_feature_names(parent_agent),
        )
        ok, msg = scoped.validate_constraints()
        if not ok:
            raise ValueError(f"Spawn refused: {msg}")

    def _validate_restored_mandate_ceiling(
        self,
        parent_agent: KestrelAgent,
        mandate: SpawnMandate,
    ) -> None:
        """Reapply live-spawn narrowing to one durable signed receipt."""

        try:
            self._validate_mandate_subset(parent_agent, mandate)
        except ValueError as error:
            raise RuntimeError(
                f"Persisted spawn mandate exceeds its parent's feature ceiling: {error}"
            ) from error

        parent_did = _loaded_agent_did(parent_agent)
        parent_name = self._agent_names.get(parent_did) if parent_did else None
        parent_mandate = (
            self._child_mandates.get(parent_name) if parent_name else None
        )
        if parent_mandate is None:
            return
        allowed = parent_mandate.max_child_depth - 1
        if allowed < 0 or mandate.max_child_depth > allowed:
            raise RuntimeError(
                "Persisted spawn mandate exceeds its parent's depth ceiling"
            )

    # ------------------------------------------------------------------
    # Per-child spawn budgets (#2113): hold from the parent on spawn, route the
    # child's spend through a ceiling'd DelegatedWallet, release the unspent hold
    # on termination.
    # ------------------------------------------------------------------

    @staticmethod
    def _mandate_budget(mandate: SpawnMandate) -> Decimal:
        """The mandate's requested budget as a Decimal (0 when unset/invalid)."""
        raw = getattr(mandate, "budget_allocation", 0) or 0
        try:
            return Decimal(str(raw))
        except Exception:  # noqa: BLE001 — a malformed budget is treated as none
            return Decimal("0")

    def _validate_budget_precondition(
        self, parent_agent: KestrelAgent, mandate: SpawnMandate
    ) -> None:
        """Refuse a positive budget the parent can't back (#2113), before spawn."""
        budget = self._mandate_budget(mandate)
        if budget <= 0:
            return
        # Budgets are enforced IN-PROCESS only: the ceiling + hold live in memory
        # and are released on termination/shutdown. A persistent (non-TTL) child
        # could outlive the process and be reloaded WITHOUT the delegated wrapper,
        # bypassing the cap — so restrict budgets to ephemeral (TTL-bounded)
        # children, which are torn down within the process and never reloaded.
        # Durable budgets for persistent children (persist `spent` + rehydrate on
        # load + crash reconciliation) are tracked in #2348.
        ttl = getattr(mandate, "ttl_seconds", 0) or 0
        if ttl <= 0:
            raise ValueError(
                "Spawn refused: a per-child budget requires an ephemeral child "
                "(ttl_seconds > 0). Budgets are enforced in-process and are not yet "
                "durable across a reload of a persistent child (#2348). Set a TTL, "
                "or spawn without a budget."
            )
        # #4328 PR-A: a delegated refund is settled only through the creditor
        # wallet's own exactly-once guarantee, which the wallet must declare
        # (with the exact status read core settles on). Every budgeted spawn
        # is refused by name, before any allocation, until such a wallet is
        # installed; so is one PR-A cannot settle yet.
        parent_wallet = getattr(parent_agent, "wallet", None)
        # The wallet settles in the parent's own database, so the parent's
        # raw storage names its backend. ``parent_agent.storage`` is the
        # privacy wrapper, which does not answer ``backend_type``.
        capability = require_delegated_settlement_capability(
            parent_wallet,
            storage_backend=getattr(
                agent_raw_storage(parent_agent), "backend_type", None
            ),
        )
        refuse_unsettled_delegated_spawn(
            parent_wallet, capability,
            child_spawn_rights=(getattr(mandate, "max_child_depth", 0) or 0) > 0,
        )
        # A declaring wallet reserves through its durable, idempotent
        # allocation, which is the affordability authority: a synchronous
        # preflight here would read a stale local snapshot.

    async def _apply_delegated_budget(
        self,
        name: str,
        parent_agent: KestrelAgent,
        child: KestrelAgent,
        mandate: SpawnMandate,
        *,
        admission: Optional[AgentOperationAdmission] = None,
    ) -> None:
        """Hold the budget from the parent and point the child's wallet at a
        ceiling'd DelegatedWallet (#2113). No-op for budget<=0."""
        budget = self._mandate_budget(mandate)
        if budget <= 0:
            return
        parent_wallet = getattr(parent_agent, "wallet", None)
        if parent_wallet is None:
            return  # precondition already refused this; defensive.
        # Do not remove the spawn candidate from this helper when the provider
        # refuses the allocation. ``_do_spawn`` owns that failure and
        # must first downgrade its durable signed receipt, then close storage
        # and withdraw routing. A nested cleanup here used to destroy the graph
        # before the receipt-first rollback could revoke that authority.
        delegated = await create_delegated_wallet(
            parent_wallet=parent_wallet,
            parent_did=parent_agent.agent_id,
            child_did=child.agent_id,
            budget=budget,
        )

        # Provider I/O may have yielded to terminal shutdown or a direct DELETE.
        # Claim the exact hold *before* any post-provider await. A positive
        # allocation is durable provider state already, so cancellation while
        # waiting for lifecycle locks must leave rollback an entry it can
        # release. The subsequent fenced check still controls whether this
        # spawn may commit governance state; it never makes an allocation
        # disappear from the cleanup owner's view.
        self._child_budgets[name] = (delegated, parent_wallet)
        if admission is not None:
            async with self._a2a_lifecycle_lock:
                async with self._lock:
                    if admission.published:
                        admitted = self._spawn_operation_is_admitted(
                            admission,
                            child,
                        )
                    else:
                        # Prepublication custody is installed by the spawn's
                        # private load callback. The exact admitted operation
                        # and child witness are authoritative here; requiring a
                        # routing binding would force custody back after ready.
                        admitted = (
                            self._operation_is_admitted(admission)
                            and admission.child is child
                            and self._agents.get(admission.name) is None
                        )
                    if not admitted:
                        raise RuntimeError(
                            "Spawn was fenced while its delegated budget was being created"
                        )
        child.wallet = delegated
        child.wallet_agent = delegated
        # Also expose it as ``_delegated_wallet`` so the spawn-status endpoint
        # reports live budget_spent / budget_remaining (#2113).
        child._delegated_wallet = delegated
        logger.info(
            "Applied delegated budget %s to child '%s' — spend now ceiling'd (#2113).",
            budget, name,
        )

    def _budgeted_child_agent_id(self, child_name: str) -> Optional[str]:
        """Resolve one held child's durable DID without requiring publication."""

        agent = self._agents.get(child_name)
        agent_id = _loaded_agent_did(agent) if agent is not None else None
        if isinstance(agent_id, str) and agent_id:
            return agent_id
        mandate = self._child_mandates.get(child_name)
        mandate_id = getattr(mandate, "child_did", None)
        if isinstance(mandate_id, str) and mandate_id:
            return mandate_id
        entry = self._child_budgets.get(child_name)
        delegated = entry[0] if isinstance(entry, tuple) and entry else None
        allocation = getattr(delegated, "allocation", None)
        allocation_id = getattr(allocation, "child_did", None)
        return allocation_id if isinstance(allocation_id, str) and allocation_id else None

    def _delegated_hold_child_agent_id(self, child_name: str) -> Optional[str]:
        """Resolve only a live delegated-budget hold, never a mandate cache."""

        entry = self._child_budgets.get(child_name)
        delegated = entry[0] if isinstance(entry, tuple) and entry else None
        allocation = getattr(delegated, "allocation", None)
        allocation_id = getattr(allocation, "child_did", None)
        return (
            allocation_id
            if isinstance(allocation_id, str) and allocation_id
            else None
        )

    def _refuse_creditor_with_open_obligations(
        self, name: str, agent_id: Optional[str],
    ) -> None:
        """Refuse to remove, offboard or close the wallet of an owed creditor (C2).

        A creditor with an unsettled delegated refund must stay live with the
        wallet that reserved the hold: the refund is paid only into that
        wallet, never re-targeted and never into a closed one (#4328). An
        unreadable obligation store refuses as well (fail closed).
        """
        store = self._delegated_obligations()
        try:
            owed = store.open_for_creditor_name(name)
            if isinstance(agent_id, str) and agent_id:
                owed += [
                    record for record in store.open_for_creditor(agent_id)
                    if record not in owed
                ]
        except DelegatedObligationStoreError as error:
            raise ValueError(
                f"Cannot remove '{name}': its delegated refund obligations "
                f"cannot be read ({error})."
            ) from error
        if owed:
            raise ValueError(
                f"Cannot remove '{name}': it is owed {len(owed)} unsettled "
                "delegated refund(s) "
                + ", ".join(
                    f"{record.allocation_id} from {record.debtor_name} "
                    f"({record.reason or record.state}"
                    + (f": {record.source}" if record.source else "")
                    + ")"
                    for record in owed
                )
                + ". It stays live until they settle or an operator resolves them."
            )

    def _has_budgeted_descendants(
        self,
        name: str,
        *,
        known_agent_id: Optional[str] = None,
    ) -> bool:
        """True if any descendant of ``name`` still holds or owes a budget.

        A descendant counts while it holds a delegated budget
        (``_child_budgets``, #2113) or still owes an unsettled refund
        obligation (#4328, C4). An already-settled descendant (remove_agent
        settles its refund but keeps its ``_parent_children`` entry) no longer
        counts. While any hold or obligation exists, a name whose DID cannot be
        resolved counts as having descendants: its children cannot be ruled
        out (fail closed). An unreadable obligation store fails closed too.
        """
        try:
            obligations = self._delegated_obligations().obligations()
        except DelegatedObligationStoreError:
            logger.error(
                "Delegated obligations cannot be read; %r is treated as having "
                "budgeted descendants",
                name,
                exc_info=True,
            )
            return True
        owing = {record.debtor_did for record in obligations}
        if not self._child_budgets and not owing:
            return False
        seen: set = set()

        def orphaned_creditor() -> bool:
            """Whether a hold or obligation names a creditor no known name maps to.

            ``name``'s own hold and obligations are owed to its parent, never
            by a descendant of ``name``, so they do not count.
            """
            creditors = [
                record.creditor_did for record in obligations
                if record.debtor_name.casefold() != name.casefold()
            ]
            for held_name, entry in self._child_budgets.items():
                if held_name.casefold() == name.casefold():
                    continue
                delegated = entry[0] if isinstance(entry, tuple) and entry else None
                creditors.append(
                    getattr(getattr(delegated, "allocation", None), "parent_did", None)
                )
            return any(
                not isinstance(creditor, str)
                or not creditor
                or creditor not in self._agent_names
                for creditor in creditors
            )

        def visit(n: str, did: Optional[str] = None, *, root: bool = False) -> bool:
            did = did or self._budgeted_child_agent_id(n)
            if not did and root:
                _published_name, published = self._published_agent_binding(n)
                did = _loaded_agent_did(published) if published is not None else None
            if not did:
                # A name whose DID cannot be resolved cannot have its children
                # ruled out. For the name being removed that is possible only
                # while some hold or obligation names a creditor the manager
                # cannot map to a name; a descendant always fails closed.
                return orphaned_creditor() if root else True
            for child in self._parent_children.get(did, []):
                if child in seen:
                    continue
                seen.add(child)
                if child in self._child_budgets:
                    return True
                child_did = self._budgeted_child_agent_id(child)
                if child_did in owing:
                    return True
                if visit(child, child_did):
                    return True
            return False

        return visit(name, known_agent_id, root=True)

    def _stopped_with_deferred_refund(self, child_name: str) -> bool:
        """Whether ``child_name`` is stopped with its refund deferred (#4328).

        Its delegated-budget hold stays in ``_child_budgets`` until its
        storage lets go, but the child itself is no longer running: its
        refund is registered on its retained storage handle, with its durable
        obligation already recorded. A spawn rollback treats that hold as
        owned by the deferred release, not left behind, so it does not retry.
        """
        return (
            self._agents.get(child_name) is None
            and self._releases().deferred_refund(child_name)
        )

    async def _has_authoritative_descendants_under_lease(
        self,
        name: str,
        *,
        known_agent_id: Optional[str] = None,
        allow_stopped_persistent: bool = False,
    ) -> bool:
        """Whether removal would orphan descendants proven under the writer.

        Every caller owns ``_a2a_lifecycle_lock`` for writing, so calling the
        public authority query here would self-deadlock trying to acquire its
        reader lease. Revalidate the durable graph directly under the already
        stronger lease. A cold, unpublished identity has no loaded verification
        key; in that exceptional path a committed signed projection remains a
        conservative destruction interlock, never a grant of child control.
        """

        agent_id = known_agent_id
        if not agent_id:
            _published_name, current = self._published_agent_binding(name)
            agent_id = _loaded_agent_did(current) if current is not None else None
        if not agent_id:
            _authority_name, agent_id = self._scheduler_authority_binding_by_name(
                name
            )
        if not agent_id:
            return False

        # A deliberately stopped persistent child is absent from the live
        # signature query by design: cold registry state must never grant peer
        # authority. Its exact, previously verified restart witness blocks
        # destructive parent offboarding and ordinary direct removal. A
        # coordinated *non-destructive fleet shutdown* may quiesce the parent
        # while retaining both startup rows for the next boot.
        persistent_children = self._persistent_spawn_cleanup_children(agent_id)
        stopped_persistent_dids = {
            child_did
            for child_name, child_did in persistent_children
            if self._published_agent_binding(child_name)[1] is None
            and child_name not in self._child_budgets
            and self._scheduler_authority_binding_by_name(child_name)[1] is None
            and not self._quarantined_cleanup_name_is_reserved(
                self._canonical_agent_name(child_name)
            )
        }
        if persistent_children and (
            not allow_stopped_persistent
            or len(stopped_persistent_dids) != len(persistent_children)
        ):
            return True

        loaded_parent = next(
            (
                candidate
                for candidate in self._agents.values()
                if agent_id in _loaded_agent_bound_dids(candidate)
            ),
            None,
        )
        parent_bound_dids = (
            _loaded_agent_bound_dids(loaded_parent)
            if loaded_parent is not None
            else {agent_id}
        )
        lifecycle = vars(self).get("_lifecycle")
        tracked_child = getattr(type(lifecycle), "tracked_child_did", None)
        owns_finalization = getattr(type(lifecycle), "owns_finalization", None)
        lifecycle_owns_parent_teardown = callable(owns_finalization) and owns_finalization(
            lifecycle,
            name,
            agent_id,
        )
        registry_cleanup_witnesses = (
            ()
            if lifecycle_owns_parent_teardown
            else tuple(
                witness
                for witness in self._registry_spawn_cleanup_witnesses(agent_id)
                if not callable(tracked_child)
                or tracked_child(
                    lifecycle,
                    parent_did=agent_id,
                    child_name=witness.child_name,
                )
                != witness.child_did
            )
        )
        registry_cleanup_is_cold = all(
            self._published_agent_binding(witness.child_name)[1] is None
            and witness.child_name not in self._child_budgets
            and self._scheduler_authority_binding_by_name(witness.child_name)[1]
            is None
            and not self._quarantined_cleanup_name_is_reserved(
                self._canonical_agent_name(witness.child_name)
            )
            for witness in registry_cleanup_witnesses
        )
        if registry_cleanup_witnesses and (
            not allow_stopped_persistent or not registry_cleanup_is_cold
        ):
            return True

        projected_descendant = any(
            isinstance(mandate, SpawnMandate)
            and bool(mandate.parent_signature)
            and mandate.authority_committed
            and mandate.parent_did in parent_bound_dids
            and (
                not allow_stopped_persistent
                or mandate.child_did not in stopped_persistent_dids
            )
            for mandate in self._child_mandates.values()
        )
        if not projected_descendant:
            # The verified query draws candidates from this same signed
            # receipt projection. An inbound receipt on ``name`` is not an
            # outgoing descendant and must not make leaf removal depend on an
            # unrelated durable read.
            return False

        relations = await self._verified_spawn_relations_under_lease()
        if any(
            parent_did == agent_id
            and (
                not allow_stopped_persistent
                or child_did not in stopped_persistent_dids
            )
            for child_did, (parent_did, _name) in relations.items()
        ):
            return True

        if loaded_parent is not None:
            return False

        # Administrative removal can target a configured identity while it is
        # cold. Without that parent's loaded key the manager cannot re-grant
        # authority, but it must not destructively offboard a durable parent
        # whose committed child receipt is still projected from an earlier
        # verified load. Restrict this fail-closed fallback to exact signed
        # mandate data; `_parent_children` alone remains non-authoritative.
        return projected_descendant

    def _releases(self) -> AgentResourceReleases:
        """The retained storage handles of this manager's stopped agents (#4328).

        Every irreversible release of an agent's resources goes through its
        ``release_agent_resources``: see ``agent_release``.
        """
        releases = vars(self).get("_agent_resource_releases")
        if releases is None:
            releases = self._agent_resource_releases = AgentResourceReleases(self)
        return releases

    def _retain_agent_storage(
        self, name: str, agent: object, *,
        shutdown: Optional["asyncio.Future[object]"] = None,
    ) -> None:
        """Retain ``agent``'s storage handle as its shutdown starts.

        Called before any release of the agent is admitted, offboarding
        included. Only the agent's primary database and the shutdown future
        are kept, never the agent.
        """
        self._releases().retain(
            name,
            agent_storage_retirement_handle(agent, shutdown=shutdown),
            agent_id=_loaded_agent_did(agent),
        )

    def agent_releases_pending(self) -> bool:
        """Whether any stopped agent's storage or deferred release is outstanding."""
        return self._releases().pending

    def resume_deferred_agent_releases(self) -> None:
        """Re-arm registered releases whose runner ended with its event loop."""
        self._releases().resume_deferred_releases()

    def deferred_agent_release_failures(self) -> list[BaseException]:
        """Failures of releases that ran once their storage let go, and every
        storage close that failed, while the record that owns each is
        outstanding (``_settle_agent_release``)."""
        return list(self._releases().deferred_release_failures)

    def release_after_failed_storage_retirement(self, name: str) -> bool:
        """Operator: release ``name`` although its storage close failed.

        Nothing of an agent whose close failed is released automatically
        (rv-4328-2). This runs its registered release once and lets the name
        go, and drops the failure that close recorded. Returns False when
        ``name`` has no failed retirement.
        """
        return self._releases().release_after_failed_retirement(name)

    def agent_release_health(self) -> dict[str, object]:
        """What is not yet released, for health (#4328, C3).

        Deferred releases (storage still retiring), failed storage closes
        (held for an operator), the failures deferred releases left, each
        with the record that owns it (``deferred_agent_release_failures``),
        and the delegated refund obligations exactly
        as the store's one programmatic read reports them
        (``DelegatedObligationStore.report``: every deferral reason with its
        count and oldest age, every hold source, the (f) occurrences per
        pass). ``stranded_deferred_obligations`` is read from that same
        report: the obligations with no amount whose release no live owner
        holds.
        """
        releases = self._releases()
        deferred = releases.deferred_names()
        # What keeps a server from letting this manager go: each with the
        # one record that owns it, by which an operator clears it.
        deferred_failures = [
            {
                "agent_name": failure.agent_name,
                "record": failure.record,
                "failure": _bounded_shutdown_metadata(
                    f"{public_exception_type_name(failure.error)}: {failure.error}"
                ),
            }
            for failure in releases.outstanding_failures()
        ]
        stranded: list[dict[str, object]] = []
        try:
            obligations: dict[str, object] = self.delegated_obligation_report()
            # A refund whose debtor's release this process no longer owns,
            # before that release fixed its amount: a crash ended it.
            # Nothing in core will settle it; only an operator resolves it.
            owned = {name.casefold() for name in (*deferred, *self._child_budgets)}
            stranded = [
                {
                    "allocation_id": entry["allocation_id"],
                    "creditor_agent_id": entry["creditor_agent_id"],
                    "debtor_name": entry["debtor_name"],
                }
                for entry in obligations["obligations"]
                if entry["amount"] is None
                and entry["debtor_name"].casefold() not in owned
            ]
        except DelegatedObligationStoreError as error:
            obligations = {"error": str(error)}
        return {
            "deferred_releases": deferred,
            "failed_storage_retirements": releases.failed_retirements(),
            "deferred_release_failures": deferred_failures,
            "delegated_refund_obligations": obligations,
            "stranded_deferred_obligations": stranded,
        }

    def delegated_obligation_report(self) -> dict[str, object]:
        """The single programmatic read of delegated refund obligations.

        ct-4328-3 (6): for every deferral reason (zero counts included) its
        count and the age of its oldest obligation, the count of every
        operator_conflict_hold source tag, and the (f) occurrences of each
        recent settlement pass. Health reports exactly this.
        """
        return self._delegated_obligations().report(self._settlement_now())

    async def resolve_delegated_obligation(
        self, allocation_id: str, creditor_agent_id: str,
    ) -> bool:
        """Operator: drop one obligation reconciled outside core.

        Use only once the creditor wallet's own record has been reconciled;
        nothing core does clears a hold automatically. Returns False when no
        such obligation is recorded. It waits for a settlement pass in
        progress (the settlement lock), so a pass never writes back an
        obligation resolved while it awaited the wallet.
        """
        async with self._delegated_settlement_lock():
            store = self._delegated_obligations()
            if store.get(allocation_id, creditor_agent_id) is None:
                return False
            store.settle(allocation_id, creditor_agent_id)
        logger.warning(
            "Operator resolved delegated refund obligation %s owed to %s",
            allocation_id, creditor_agent_id,
        )
        return True

    async def settle_open_delegated_obligations(
        self, creditor_name: str,
    ) -> DelegatedSettlementPass:
        """Operator: run one settlement pass for a live creditor.

        The pass (trigger ``operator``) covers every obligation owed to the
        creditor and, leaf-first, every obligation owed to their debtors.
        Each obligation not in operator_conflict_hold starts again at (1),
        the wallet's status read, so a refund already paid is never paid
        again, and is paid only into its own live creditor's wallet. An
        obligation whose release ``release_agent_resources`` still owns is
        skipped, never overtaken.
        """
        creditor = self.get_agent(creditor_name)
        creditor_did = _loaded_agent_did(creditor) if creditor is not None else None
        wallet = getattr(creditor, "wallet", None)
        if (
            not creditor_did
            or wallet is None
            or self._live_creditor(creditor_did) is not creditor
        ):
            raise ValueError(
                f"Creditor '{creditor_name}' is not live with a wallet; its "
                "delegated refunds are never paid elsewhere."
            )
        def select(store: DelegatedObligationStore) -> list[tuple[str, str]]:
            records = store.obligations()
            return [
                record.key
                for record in with_descendant_obligations(
                    [record for record in records if record.creditor_agent_id == creditor_did],
                    records,
                )
            ]

        def release_in_progress(record: DelegatedRefundObligation) -> bool:
            # Its release is still owned by ``release_agent_resources``:
            # deferred, or settling now.
            return (
                self._releases().reserves(record.debtor_name)
                or record.debtor_name in self._child_budgets
            )

        return await self._run_delegated_settlement_pass(
            TRIGGER_OPERATOR,
            select,
            wallet_for=lambda record: self._live_creditor_wallet(record.creditor_did),
            release_in_progress=release_in_progress,
        )

    def _settlement_now(self) -> datetime:
        """Wall-clock time for settlement passes and their bounds."""
        return utc_now()

    def _delegated_settlement_lock(self) -> asyncio.Lock:
        """Serializes settlement passes and operator resolves (#4328).

        Every settlement pass holds it from its first read of the store to its
        last write, and so does ``resolve_delegated_obligation``. Two passes
        over one obligation therefore never interleave: the second reads what
        the first wrote (its ``last_pass_at``, its streak, or no record once
        settled), so the minimum interval holds and at most one mutating call
        is made for an obligation at a time.
        """
        lock = vars(self).get("_delegated_settlement_serial")
        if lock is None:
            lock = self._delegated_settlement_serial = asyncio.Lock()
        return lock

    def _live_creditor_wallet(self, creditor_did: str):
        """The wallet of the live creditor under ``creditor_did`` (``_live_creditor``), or None."""
        creditor = self._live_creditor(creditor_did)
        return getattr(creditor, "wallet", None) if creditor is not None else None

    async def _run_delegated_settlement_pass(
        self,
        trigger: str,
        select: Callable[[DelegatedObligationStore], list[tuple[str, str]]],
        *,
        wallet_for,
        release_in_progress=lambda _record: False,
    ) -> DelegatedSettlementPass:
        """One settlement pass over what ``select`` chooses (ct-4328-3 Part C (5), (6)).

        Leaf-first: an obligation is routed after those owed to its debtor,
        and one with an open descendant obligation is deferred
        ``awaiting_child_settlement`` without a read or call. Otherwise it
        goes through ``settle_delegated_allocation`` once: at most one
        mutating call, then one fresh status read. An obligation is skipped,
        unchanged, while it is in operator_conflict_hold, has no amount yet,
        had a completed pass less than ``SETTLEMENT_PASS_MIN_INTERVAL`` ago,
        has no live creditor wallet (``wallet_for`` returns None), or is still
        owned by its release. Each outcome is committed as it is reached, with
        the (f) bound applied to its durable streak. A completed pass is
        logged with its (f) occurrences; a pass ended by cancellation or an
        execution-control error is not complete and records nothing more.

        The pass holds ``_delegated_settlement_lock`` throughout; ``select``
        chooses its obligations' keys under that lock (and may commit the
        debtor's pointer there). Every write made after awaiting the wallet
        is a compare-and-set against the record this pass read
        (``record_if_unchanged`` / ``settle_if_unchanged``): a record that
        changed or disappeared meanwhile is skipped
        (``changed_during_pass``) and nothing is written back.
        """
        async with self._delegated_settlement_lock():
            store = self._delegated_obligations()
            started = self._settlement_now()
            wanted = set(select(store))
            scope = leaf_first(
                [record for record in store.obligations() if record.key in wanted],
                store.obligations(),
            )
            results: list[ObligationPassResult] = []
            read_unavailable = 0

            def skipped(record: DelegatedRefundObligation, because: str) -> None:
                results.append(ObligationPassResult(
                    record.allocation_id, record.creditor_agent_id, "skipped",
                    skipped_because=because, obligation=record,
                ))

            for planned in scope:
                # Re-read: an obligation routed earlier in this pass may have
                # settled one this one waits on.
                record = store.get(*planned.key)
                if record is None:
                    continue
                now = self._settlement_now()
                if record.is_operator_hold:
                    skipped(record, SKIPPED_OPERATOR_CONFLICT_HOLD)
                    continue
                if record.amount is None:
                    skipped(record, SKIPPED_AMOUNT_NOT_FIXED)
                    continue
                if release_in_progress(record):
                    skipped(record, SKIPPED_RELEASE_IN_PROGRESS)
                    continue
                if not pass_is_due(record, now):
                    skipped(record, SKIPPED_MIN_INTERVAL)
                    continue
                if has_open_descendant_obligation(record, store.obligations()):
                    waiting = store.record(deferred_after_pass(
                        record, reason=DEFER_AWAITING_CHILD_SETTLEMENT, source=None,
                        detail="an obligation owed to this debtor is not yet settled",
                        now=now, read_made=False, read_unavailable_at=None,
                    ))
                    results.append(ObligationPassResult(
                        record.allocation_id, record.creditor_agent_id, "deferred",
                        reason=waiting.reason, detail=waiting.detail, obligation=waiting,
                    ))
                    continue
                wallet = wallet_for(record)
                if wallet is None:
                    skipped(record, SKIPPED_CREDITOR_NOT_LIVE)
                    continue
                settlement = await settle_delegated_allocation(
                    wallet,
                    allocation_id=record.allocation_id,
                    agent_id=record.creditor_agent_id,
                    remaining=Decimal(record.amount),
                    held_amount=Decimal(record.allocation_amount),
                    currency=record.currency,
                )
                if settlement.read_unavailable_at is not None:
                    read_unavailable += 1
                if settlement.outcome is DelegatedSettlementOutcome.SETTLED:
                    if not store.settle_if_unchanged(record):
                        skipped(record, SKIPPED_CHANGED_DURING_PASS)
                        continue
                    results.append(ObligationPassResult(
                        record.allocation_id, record.creditor_agent_id, "settled",
                        detail=settlement.detail,
                    ))
                    continue
                deferred = store.record_if_unchanged(record, deferred_after_pass(
                    record, reason=settlement.reason, source=settlement.source,
                    detail=settlement.detail, now=self._settlement_now(),
                    read_made=settlement.read_made,
                    read_unavailable_at=settlement.read_unavailable_at,
                ))
                if deferred is None:
                    skipped(record, SKIPPED_CHANGED_DURING_PASS)
                    continue
                results.append(ObligationPassResult(
                    record.allocation_id, record.creditor_agent_id, "deferred",
                    reason=deferred.reason, source=deferred.source,
                    detail=deferred.detail, obligation=deferred,
                ))
            entry = store.record_pass(
                trigger=trigger, started_at=started, finished_at=self._settlement_now(),
                obligations=sum(result.outcome != "skipped" for result in results),
                read_unavailable=read_unavailable,
            )
            return DelegatedSettlementPass(entry, tuple(results))

    def _admit_agent_release(
        self, name: str, release: AgentRelease,
    ) -> "_AdmittedAgentRelease":
        """Admit ``release`` now. Only ``release_agent_resources`` calls it."""
        runtime_removal = (
            self._admit_runtime_namespace_removal(release.runtime)
            if release.runtime is not None
            else None
        )
        budget_release = None
        if release.refund:
            budget_release = (
                self._start_child_budget_release(name)
                if release.refund_registered
                else self._start_owned_child_budget_release(name)
            )
        return _AdmittedAgentRelease(
            budget_release=budget_release,
            runtime_removal=runtime_removal,
            runtime_agent_id=(
                release.runtime.agent_id if release.runtime is not None else None
            ),
        )

    def _admit_runtime_namespace_removal(
        self, runtime: RuntimeNamespaceRelease,
    ) -> "InflightRuntimeOffboarding | _OwnedLifecycleOperation":
        """Start one secure runtime namespace removal; the only place one runs.

        An administrative removal is registered for the terminal drain to
        join. One owned by a quarantine reaper or a deferred release is owned
        and joined by that owner instead.
        """
        from kestrel_sovereign.features.isolated_runtime import (
            RuntimeNamespaceCleanupOutcome,
            remove_agent_runtime_namespace,
            remove_runtime_namespace,
        )

        async def cleanup_and_retire() -> object:
            if runtime.target_error is not None:
                raise runtime.target_error
            if runtime.agent is not None:
                result = await asyncio.to_thread(
                    remove_agent_runtime_namespace, runtime.agent,
                )
            else:
                result = await asyncio.to_thread(
                    remove_runtime_namespace,
                    runtime.scope,
                    runtime.owner,
                    runtime.legacy_root,
                )
            if (
                runtime.retire_persistent_registration
                and result is RuntimeNamespaceCleanupOutcome.REMOVED
            ):
                async with self._lock:
                    self._retire_persistent_spawn_registration(
                        runtime.agent_name, runtime.agent_id,
                    )
            return result

        if runtime.registered:
            return self._register_runtime_offboarding(
                cleanup_and_retire,
                name=runtime.agent_name,
                agent_id=runtime.agent_id,
                runtime_path=runtime.runtime_path,
            )
        removal = _OwnedLifecycleOperation(
            cleanup_and_retire,
            phase="isolated_runtime_namespace_quarantined_offboard",
            resource=runtime.agent,
        )
        removal.start(runtime.agent_name)
        return removal

    async def _settle_agent_release(
        self, name: str, admission: "_AdmittedAgentRelease",
    ) -> list[DeferredReleaseFailure]:
        """Join a release that ran once its storage let go; keep its failures.

        Each failure is kept only while the one record that owns it is
        outstanding (``DeferredReleaseFailure``), so acknowledging that
        record lets go of the failure too, and a manager kept for it is not
        kept for good:

        * a refund failure is owned by its unsafe ordinary-release record
          (``acknowledge_unsafe_removal_budget_release_failure``), which its
          completion observer keeps (recorded here if it did not);
        * a held refund (``DelegatedRefundHeld``) is owned by its durable
          obligation in operator_conflict_hold, which health reports and an
          operator resolves; it outlives the manager, so it is not kept here;
        * a removal failure is owned by its unsafe quarantined cleanup
          record, which keeps the name reserved until an operator
          acknowledges it (``acknowledge_unsafe_quarantined_shutdown_failure``).
        """
        failures: list[DeferredReleaseFailure] = []
        if admission.budget_release is not None:
            record = admission.budget_release
            evictions_before = self._unsafe_removal_budget_release_failure_evictions
            current = asyncio.current_task()
            withdrawals_before = current.cancelling() if current is not None else 0
            refund_failure: Optional[BaseException] = None
            try:
                await self._await_child_budget_release_cancellation_safe(record.task)
            except asyncio.CancelledError:
                if current is not None and current.cancelling() > withdrawals_before:
                    raise  # This release itself was cancelled.
                refund_failure = asyncio.CancelledError("deferred refund was cancelled")
            except DelegatedRefundHeld as held:
                logger.warning(
                    "Deferred refund of agent %r is held for an operator by its "
                    "obligation: %s", name, held,
                )
            except BaseException as error:  # noqa: BLE001 - nobody else can report it
                # A deferred release has no caller to raise to. Keep the
                # failure for the owner that later lets this manager go.
                refund_failure = error
            if refund_failure is not None:
                failures.append(self._deferred_refund_failure(
                    name, record, refund_failure, evictions_before=evictions_before,
                ))
        removal = admission.runtime_removal
        if removal is not None:
            cancelled, _finite_failure = await removal.join(name)
            failure = removal.failure
            agent_id = admission.runtime_agent_id or name
            if failure is None and not cancelled:
                failure = _runtime_offboarding_outcome_error(
                    agent_name=name,
                    agent_id=agent_id,
                    result=removal.admission.task.result(),
                )
                if isinstance(failure, RuntimeOffboardingNotPerformedError):
                    logger.warning(
                        "Deferred runtime offboarding of agent %r removed nothing: %s",
                        name, failure,
                    )
                    failure = None
            if failure is not None:
                self._next_shutdown_reaper_id += 1
                now = time.monotonic()
                reaper_id = _bounded_shutdown_metadata(
                    f"{self._next_shutdown_reaper_id}:{name}"
                )
                cleanup_evictions_before = (
                    self._unsafe_quarantined_shutdown_failure_evictions
                )
                self._retain_unsafe_quarantined_history(QuarantinedShutdownHistory(
                    reaper_id=reaper_id,
                    agent_name=_bounded_shutdown_metadata(name),
                    canonical_agent_name=_bounded_shutdown_metadata(
                        self._canonical_agent_name(name)
                    ),
                    agent_id=_bounded_shutdown_metadata(agent_id),
                    started_monotonic=now,
                    completed_monotonic=now,
                    failure=_bounded_shutdown_metadata(
                        f"{public_exception_type_name(failure)}: {failure}"
                    ),
                ))
                failures.append(DeferredReleaseFailure(
                    error=failure,
                    agent_name=name,
                    record=f"unsafe_quarantined_shutdown:{reaper_id}",
                    outstanding=functools.partial(
                        self._unsafe_cleanup_record_outstanding,
                        reaper_id, cleanup_evictions_before,
                    ),
                ))
                logger.error(
                    "Deferred runtime offboarding of agent %r failed: %s",
                    name, failure,
                )
        return failures

    def _deferred_refund_failure(
        self, name: str, record: InflightRemovalBudgetRelease,
        failure: BaseException, *, evictions_before: int,
    ) -> DeferredReleaseFailure:
        """``failure``, kept while its unsafe ordinary-release record is.

        The refund's completion observer records that evidence for a
        registered release. If it did not (and the record was not evicted
        meanwhile), it is recorded here, so the failure always has a record
        an operator acknowledges.
        """
        if (
            record.release_id not in self._unsafe_removal_budget_release_failures
            and self._unsafe_removal_budget_release_failure_evictions == evictions_before
        ):
            self._record_unsafe_removal_budget_release_failure(record, failure)
        return DeferredReleaseFailure(
            error=failure,
            agent_name=name,
            record=f"unsafe_removal_budget_release:{record.release_id}",
            outstanding=functools.partial(
                self._unsafe_refund_record_outstanding,
                record.release_id, evictions_before,
            ),
        )

    def _unsafe_refund_record_outstanding(
        self, release_id: str, evictions_before: int,
    ) -> bool:
        """Whether unsafe ordinary-release record ``release_id`` is unacknowledged.

        Evicted to keep its bound, it stays outstanding until the aggregate
        eviction acknowledgement covers it.
        """
        if release_id in self._unsafe_removal_budget_release_failures:
            return True
        return (
            self._unsafe_removal_budget_release_failure_evictions > evictions_before
            and self.unsafe_removal_budget_release_failure_eviction_count > 0
        )

    def _unsafe_cleanup_record_outstanding(
        self, reaper_id: str, evictions_before: int,
    ) -> bool:
        """Whether unsafe quarantined cleanup record ``reaper_id`` is unacknowledged.

        Evicted to keep its bound, it stays outstanding until the aggregate
        eviction acknowledgement covers it.
        """
        if reaper_id in self._unsafe_quarantined_shutdown_failures:
            return True
        return (
            self._unsafe_quarantined_shutdown_failure_evictions > evictions_before
            and self.unsafe_quarantined_shutdown_failure_eviction_count > 0
        )

    async def _agent_release_ready(self) -> None:
        """Wait until a terminal drain no longer seals release admission."""
        while self._quarantined_shutdown_handoffs_sealed:
            # Sealed means closed; never return at once while sealed.
            self._quarantined_shutdown_handoffs_open.clear()
            await self._quarantined_shutdown_handoffs_open.wait()

    def _agent_release_admissible(self) -> bool:
        return not self._quarantined_shutdown_handoffs_sealed

    def _agent_release_lock(self) -> asyncio.Lock:
        return self._lock

    async def _agent_released(self, name: str) -> None:
        """Reconcile child tracking once a deferred release has finished."""
        try:
            await self._reconcile_fully_removed_child_tracking()
        except BaseException as error:
            if not _is_lifecycle_terminal_outcome(error):
                raise
            logger.warning(
                "Child tracking was not reconciled after agent %r was released: %s",
                name, error,
            )

    async def _release_child_budget(self, child_name: str) -> None:
        """Settle a terminated child's unspent budget with its creditor (#2113).

        The admitted release task is the terminal owner of this refund: a
        failure must reach it so removal and a later terminal drain retain
        unsafe evidence instead of certifying an unknown refund state.
        ``_release_child_budget_entry`` commits the refund's durable host
        obligation before it calls the creditor wallet (#4328). The hold entry
        is dropped only after that commit: once settled, deferred to a fencing
        release, or held for an operator. A held refund is raised, and the
        obligation, never the in-memory hold, owns it from then on, so nothing
        retries it automatically. A failure before the commit keeps the entry.
        The cascade case (a budgeted child with budgeted descendants) is
        handled by ``terminate_child`` recursing: each descendant releases its
        own hold.
        """
        entry = self._child_budgets.get(child_name)
        if entry is None:
            return
        delegated, parent_wallet = entry
        try:
            await self._release_child_budget_entry(
                child_name, delegated=delegated, parent_wallet=parent_wallet
            )
        except DelegatedRefundHeld:
            self._drop_child_budget_entry(child_name, entry)
            raise
        self._drop_child_budget_entry(child_name, entry)

    def _drop_child_budget_entry(self, child_name: str, entry: tuple) -> None:
        # A concurrent terminal owner can only join this exact release task;
        # it must not make the hold look released before the obligation that
        # now owns it is committed. Remove only the original entry.
        if self._child_budgets.get(child_name) is entry:
            self._child_budgets.pop(child_name, None)

    def _delegated_obligations(self) -> DelegatedObligationStore:
        """The host's durable delegated refund obligations (#4328)."""
        store = vars(self).get("_delegated_obligation_store")
        if store is None:
            store = self._delegated_obligation_store = DelegatedObligationStore(
                self._base_data_dir
            )
        return store

    def _delegated_obligation_pointer(
        self, child_name: str, delegated, parent_wallet, *,
        amount: Optional[Decimal] = None, detail: str = "",
    ) -> DelegatedRefundObligation:
        """An ``open`` obligation for ``child_name``'s hold: not deferred, so
        no reason; ``amount`` once the release fixed it."""
        allocation = delegated.allocation
        creditor = allocation.parent_did
        return DelegatedRefundObligation(
            allocation_id=allocation.allocation_id,
            creditor_agent_id=creditor,
            creditor_did=creditor,
            creditor_name=self._agent_names.get(creditor) or "",
            debtor_name=child_name,
            debtor_did=allocation.child_did,
            allocation_amount=str(allocation.amount),
            currency=_currency_value(_default_currency_for(parent_wallet)),
            state=STATE_OPEN,
            amount=None if amount is None else str(amount),
            detail=detail,
        )

    def _live_creditor(self, creditor_did: str):
        """The creditor published under ``creditor_did`` while it is not
        shutting down, or None.

        A delegated refund is paid only into its original creditor's wallet
        while that creditor is live (rv-4328-3): never re-targeted, and never
        into a wallet that is closing or closed. A creditor is shutting down
        once its public route is fenced (``remove_agent`` fences it before
        its shutdown starts) or, as a standalone root, once
        ``shutdown_spawn_authority_tree`` stopped its descendants and until
        ``restore_spawn_authority_tree`` restores it. Every refund path asks
        this one predicate.
        """
        name = self._agent_names.get(creditor_did)
        creditor = self._agents.get(name) if isinstance(name, str) else None
        if creditor is None or self._agent_route_is_fenced(name, creditor):
            return None
        if any(creditor is stopped for stopped in self._stopped_spawn_roots):
            return None
        return creditor

    def _creditor_wallet_is_live(self, creditor_did: str, parent_wallet) -> bool:
        """Whether the original creditor is live with the original wallet.

        A refund is paid only into the wallet that reserved the hold, while
        its agent is live (``_live_creditor``): never re-targeted, never into
        a closing or closed wallet.
        """
        creditor = self._live_creditor(creditor_did)
        return creditor is not None and getattr(creditor, "wallet", None) is parent_wallet

    async def _release_child_budget_entry(
        self, child_name: str, *, delegated, parent_wallet
    ) -> None:
        """Settle an already-reserved hold through its durable obligation.

        1. Fence the child and fix the refundable amount.
        2. Commit the host obligation pointer, keyed ``(allocation_id,
           creditor agent_id)``, with that amount and currency: before any
           call to the creditor wallet, and before the caller
           (``_release_child_budget``) drops the ``_child_budgets`` hold
           (C1a).
        3. Run one settlement pass over it (trigger ``debtor_release``,
           ct-4328-3 Part C), paid only into ``parent_wallet`` and only while
           its creditor is live with it. Only the wallet's status read
           settles it.

        An obligation in operator_conflict_hold is raised as
        :class:`DelegatedRefundHeld` and never retried. Any other deferral,
        or a pass that could not route it yet (no live creditor), leaves the
        obligation to a later pass and is not a failure.
        """
        store = self._delegated_obligations()
        allocation = delegated.allocation
        key = (allocation.allocation_id, allocation.parent_did)
        seen = store.get(*key)
        if seen is not None and seen.is_operator_hold:
            # An operator hold is never retried automatically.
            raise DelegatedRefundHeld(seen)
        unspent = await delegated.prepare_settlement()

        def select(store: DelegatedObligationStore) -> list[tuple[str, str]]:
            # Under the settlement lock, so no pass or resolve interleaves
            # between this write and the pass that routes it.
            current = store.get(*key)
            if current is not None and current.is_operator_hold:
                raise DelegatedRefundHeld(current)
            if current is None:
                if seen is not None:
                    # An operator resolved it while the child was fenced.
                    return []
                store.record(self._delegated_obligation_pointer(
                    child_name, delegated, parent_wallet, amount=unspent,
                ))
            elif current.amount is None:
                # The record its deferral wrote: the release now fixes the amount.
                store.record(replace(current, amount=str(unspent)))
            return [key]

        def wallet_for(record: DelegatedRefundObligation):
            return (
                parent_wallet
                if self._creditor_wallet_is_live(record.creditor_did, parent_wallet)
                else None
            )

        settled_pass = await self._run_delegated_settlement_pass(
            TRIGGER_DEBTOR_RELEASE, select, wallet_for=wallet_for,
        )
        result = next(
            (
                result for result in settled_pass.results
                if (result.allocation_id, result.creditor_agent_id) == key
            ),
            None,
        )
        if result is None:
            # Not recorded when its pass ran: an operator resolved it,
            # having reconciled the creditor wallet outside core.
            logger.warning(
                "Delegated refund obligation %s owed to %s for '%s' was "
                "resolved by an operator while its release ran; core does "
                "not settle it.",
                key[0], key[1], child_name,
            )
            return
        if result.outcome == "settled":
            logger.info(
                "Settled delegated budget for '%s': returned %s to its creditor "
                "(#2113, #4328).",
                child_name,
                unspent,
            )
            return
        if result.obligation is not None and result.obligation.is_operator_hold:
            raise DelegatedRefundHeld(result.obligation)
        logger.warning(
            "Delegated budget for '%s' is not settled yet (%s): %s",
            child_name,
            result.reason or result.skipped_because,
            result.detail or "its obligation waits for a later settlement pass",
        )

    def _agent_release_deferred(
        self, name: str, release: AgentRelease, reason: str,
    ) -> None:
        """Record a deferred refund as a durable obligation (rv-4328-3).

        Its amount is fixed only when the refund runs; until then the record
        is ``open`` with no amount: it names the allocation, its creditor and
        its ceiling, so a crash leaves the debt visible rather than silent.
        The release's own deferral (``reason``) is not a settlement deferral
        reason, so the record carries none (ct-4328-3 (6)).
        """
        if not release.refund:
            return
        entry = self._child_budgets.get(name)
        if not isinstance(entry, tuple) or len(entry) != 2:
            return
        delegated, parent_wallet = entry
        allocation = getattr(delegated, "allocation", None)
        if allocation is None:
            return
        store = self._delegated_obligations()
        if store.get(allocation.allocation_id, allocation.parent_did) is not None:
            return
        store.record(self._delegated_obligation_pointer(
            name, delegated, parent_wallet,
            detail=f"the debtor's release is deferred ({reason})",
        ))

    def _admit_child_budget_release(
        self, child_name: str, *, agent_id: Optional[str] = None,
        owned: bool = False,
    ) -> Optional[InflightRemovalBudgetRelease]:
        """Admit ``child_name``'s refund through ``release_agent_resources``.

        Returns the admitted release, or None when it is deferred until the
        agent's storage lets go (#4328), which is not a failure. An ``owned``
        refund is joined by its caller rather than registered as an ordinary
        release (see ``_start_owned_child_budget_release``).
        """
        outcome = self._releases().release_agent_resources(
            child_name, AgentRelease(refund=True, refund_registered=not owned),
            agent_id=agent_id,
        )
        if isinstance(outcome, AgentReleaseDeferred):
            return None
        return outcome.admission.budget_release

    def _handoff_child_budget_release_to_quarantined_reaper(
        self, child_name: str, *, agent_id: str
    ) -> bool:
        """Fence a budget now and retain its blocked refund outside DELETE.

        A cancellation-resistant cognition turn can hold the delegated wallet's
        spend lock while arbitrary provider I/O is blocked.  Fencing is
        synchronous, so no later spend can begin; the retained reaper then
        waits for the in-flight transfer and performs exactly one refund.
        """

        if self._quarantined_shutdown_handoffs_sealed:
            return False

        entry = self._child_budgets.get(child_name)
        if entry is None:
            return False
        delegated, parent_wallet = entry
        delegated.fence_spending()

        # The release keeps the exact hold until its provider confirms
        # success. Fencing does not withdraw ownership. While the agent's
        # storage is still retiring, or its shutdown still running, the
        # refund is deferred to its handle and runs once that lets go
        # (#4328): its outcome is not yet known.
        record = self._admit_child_budget_release(child_name, agent_id=agent_id)
        if record is None:
            logger.warning(
                "Fenced delegated budget for %r; its refund waits until the "
                "agent's storage has let go.",
                child_name,
            )
            return True
        task = record.task
        if task.done():
            failure = owned_task_error(task)
            if failure is not None:
                raise failure
            return True
        # The existing ordinary-release record owns this exact Task BEFORE
        # reaper publication. A refused publication leaves that owner intact;
        # terminal drains can still join it and retain late native failure.
        self._retain_quarantined_cleanup(
            name=child_name,
            agent_id=agent_id,
            task=task,
        )
        # Transfer the existing owner only after accepted publication. The
        # ordinary completion observer recognizes that its record transferred.
        self._inflight_removal_budget_releases.pop(record.release_id, None)
        if self._inflight_removal_budget_releases_by_child.get(child_name) is record:
            self._inflight_removal_budget_releases_by_child.pop(child_name, None)
        logger.warning(
            "Handed delegated budget for %r to quarantined cleanup after immediate spend fence.",
            child_name,
        )
        return True

    def _record_unsafe_removal_budget_release_failure(
        self,
        record: InflightRemovalBudgetRelease,
        failure: BaseException,
    ) -> None:
        """Retain bounded evidence for one terminal ordinary-release failure."""

        if is_execution_control_error(failure):
            # The existing terminal custody latch outlives public metadata
            # acknowledgement/eviction. A display record cannot settle an
            # original uncertain refund or retire its native evidence.
            self._quarantined_shutdown_control = _merge_manager_cleanup_control(
                self._quarantined_shutdown_control, failure,
            )
        unsafe = UnsafeRemovalBudgetReleaseFailure(
            release_id=record.release_id,
            child_name=_bounded_shutdown_metadata(record.child_name),
            started_monotonic=record.started_monotonic,
            completed_monotonic=time.monotonic(),
            failure=_bounded_shutdown_metadata(
                "budget release was cancelled"
                if isinstance(failure, asyncio.CancelledError)
                else f"{type(failure).__name__}: {failure}"
            ),
        )
        self._unsafe_removal_budget_release_failures[unsafe.release_id] = unsafe
        while (
            len(self._unsafe_removal_budget_release_failures)
            > _UNSAFE_REMOVAL_BUDGET_RELEASE_FAILURE_LIMIT
        ):
            self._unsafe_removal_budget_release_failures.pop(
                next(iter(self._unsafe_removal_budget_release_failures))
            )
            self._unsafe_removal_budget_release_failure_evictions += 1
        logger.error(
            "Ordinary child budget release %s remains unsafe for child %r: %s",
            unsafe.release_id,
            unsafe.child_name,
            unsafe.failure,
        )

    def _start_child_budget_release(
        self, child_name: str, *,
        release_operation: Optional[Callable[[], Awaitable[object]]] = None,
    ) -> InflightRemovalBudgetRelease:
        """Admit or join one ordinary child-budget release under ``_lock``."""

        admitted = self._inflight_removal_budget_releases_by_child.get(child_name)
        if admitted is not None:
            return admitted

        if self._quarantined_shutdown_handoffs_sealed:
            raise RuntimeError(
                "cannot start ordinary budget release after the terminal manager "
                "drain has been sealed"
            )
        # Reserve a release id *before* calling the legacy override seam. A
        # synchronous override can mutate its hold and raise before it returns
        # an awaitable; that is still an unsafe terminal outcome which must be
        # visible to a later drain and require explicit acknowledgement.
        self._next_removal_budget_release_id += 1
        release_id = f"ordinary-budget-release:{self._next_removal_budget_release_id}"
        started_monotonic = time.monotonic()
        budget_release = self._create_child_budget_release_task(
            child_name, release_operation,
        )
        record = InflightRemovalBudgetRelease(
            release_id=release_id,
            child_name=child_name,
            task=budget_release,
            started_monotonic=started_monotonic,
        )
        self._inflight_removal_budget_releases[release_id] = record
        self._inflight_removal_budget_releases_by_child[child_name] = record
        # Inventory acceptance BEFORE diagnostic naming or later callbacks.
        if isinstance(budget_release, asyncio.Task):
            try:
                budget_release.set_name(f"agent_budget_release:{child_name}")
            except BaseException as failure:
                cached = getattr(budget_release, "_kestrel_owned_terminal_error", None)
                if budget_release.done():
                    cached = execution_finite_error(
                        cached, owned_task_error(budget_release),
                        retain_originals=True, isolate_control_originals=True,
                    )
                budget_release._kestrel_owned_terminal_error = execution_finite_error(
                    cached,
                    failure, retain_originals=True, isolate_control_originals=True,
                )

        def observe_budget_release_completion(
            task: "asyncio.Future[object]",
        ) -> None:
            self._observe_budget_release_completion(record, task)

        # ``Future.add_done_callback`` schedules callbacks for a later loop
        # turn when the override returned an already-completed Future. Retire
        # that result now instead: an immediate DELETE/shutdown retry must
        # admit a fresh release rather than coalescing to an old failed Future.
        if budget_release.done():
            observe_budget_release_completion(budget_release)
        else:
            try:
                budget_release.add_done_callback(observe_budget_release_completion)
            except BaseException as failure:
                # Existing asynchronous release/drain consumers still own and
                # join the exact record even without the observer callback.
                budget_release._kestrel_owned_terminal_error = execution_finite_error(
                    getattr(budget_release, "_kestrel_owned_terminal_error", None),
                    failure, retain_originals=True, isolate_control_originals=True,
                )
        return record

    def _start_owned_child_budget_release(
        self, child_name: str,
    ) -> InflightRemovalBudgetRelease:
        """Start a refund its caller owns and joins: a spawn rollback's.

        It joins an ordinary release of the same child already admitted.
        Otherwise it is not registered for the terminal drain to join, so a
        sealed drain does not refuse it: the rollback that admits it is a
        failed-spawn cleanup the drain itself joins, and refused it would
        retry forever under that join. Its failure reaches the rollback,
        which retries it, so it leaves no unsafe ordinary-release evidence.
        """
        admitted = self._inflight_removal_budget_releases_by_child.get(child_name)
        if admitted is not None:
            return admitted
        self._next_removal_budget_release_id += 1
        release_id = f"owned-budget-release:{self._next_removal_budget_release_id}"
        started_monotonic = time.monotonic()
        return InflightRemovalBudgetRelease(
            release_id=release_id,
            child_name=child_name,
            task=self._create_child_budget_release_task(child_name),
            started_monotonic=started_monotonic,
        )

    def _create_child_budget_release_task(
        self, child_name: str,
        release_operation: Optional[Callable[[], Awaitable[object]]] = None,
    ) -> "asyncio.Future[object]":
        """Start ``child_name``'s refund as an owned task.

        Never raises: a failure to start it is the returned Future's
        outcome, so its owner joins it like any refund that failed.
        """
        from kestrel_sovereign._async_ownership import (
            OwnedTaskAdmission,
            owned_task_admission_error,
        )
        admission = OwnedTaskAdmission()
        try:
            release_awaitable = (
                release_operation() if release_operation is not None else
                self._release_child_budget_cancellation_safe(child_name)
            )
            # Preserve the legacy already-created Future seam; fresh
            # awaitables use canonical admission and original-error capture.
            if isinstance(release_awaitable, asyncio.Future):
                budget_release = release_awaitable
            elif inspect.isawaitable(release_awaitable):
                budget_release = create_owned_task(
                    release_awaitable, retain_originals=True,
                    retirement_resource=self._child_budgets.get(child_name),
                    admission=admission,
                )
            else:
                raise TypeError("An asyncio.Future, a coroutine or an awaitable is required")
        except BaseException as failure:
            # A failed Future gives the caller the same await/cancellation
            # contract as an asynchronously failed release, while ensuring the
            # just-reserved record can retain its evidence synchronously.
            budget_release = admission.task
            if budget_release is not None:
                budget_release._kestrel_owned_terminal_error = owned_task_admission_error(
                    self._child_budgets.get(child_name), admission, failure,
                )
            # Keep the SAME admission carrier before projecting the legacy
            # cancelled-Future state. A fresh Future cancellation has no cause.
            if budget_release is None:
                budget_release = asyncio.get_running_loop().create_future()
                budget_release._kestrel_owned_terminal_error = failure
                if isinstance(failure, asyncio.CancelledError):
                    budget_release.cancel()
                else:
                    budget_release.set_exception(failure)
        return budget_release

    def _observe_budget_release_completion(
        self, record: InflightRemovalBudgetRelease, task: "asyncio.Future[object]",
    ) -> None:
        """Retire only this completed record, whether callback or join harvests."""
        if (task is not record.task or not task.done()
            or self._inflight_removal_budget_releases.get(record.release_id) is not record):
            # A transferred Task belongs to its accepted quarantine record.
            return
        self._inflight_removal_budget_releases.pop(record.release_id, None)
        if self._inflight_removal_budget_releases_by_child.get(record.child_name) is record:
            self._inflight_removal_budget_releases_by_child.pop(record.child_name, None)
        failure = owned_task_error(task)
        if failure is not None:
            self._record_unsafe_removal_budget_release_failure(record, failure)

    async def _await_child_budget_release_cancellation_safe(
        self, budget_release: "asyncio.Future[object]", *,
        withdrawals: Optional[list[BaseException]] = None,
    ) -> bool:
        """Join one admitted budget release before reporting cancellation."""

        caller = asyncio.current_task()
        release_cancelled = bool(caller is not None and caller.cancelling())
        try:
            outcome = await await_owned_task(budget_release)
        finally:
            if budget_release.done():
                for record in tuple(self._inflight_removal_budget_releases.values()):
                    if record.task is budget_release:
                        self._observe_budget_release_completion(record, budget_release)
        if withdrawals is not None and outcome.cancellation is not None:
            if all(prior is not outcome.cancellation for prior in withdrawals):
                withdrawals.append(outcome.cancellation)
        release_cancelled = release_cancelled or outcome.cancellation is not None
        terminal = execution_finite_error(
            outcome.error, outcome.cancellation,
            self._quarantined_shutdown_control,
            *(withdrawals or ()),
            retain_originals=True, prefer_cancellation=True,
            isolate_control_originals=True,
        )
        if terminal is not None and is_execution_control_error(terminal):
            raise terminal
        # Ordinary availability preserves the historical cancellation-wins
        # contract. Native control above retains both actual original carriers.
        if release_cancelled:
            if outcome.cancellation is not None or withdrawals:
                raise terminal
            raise asyncio.CancelledError() from terminal
        if terminal is not None:
            raise terminal
        # ``_release_child_budget_cancellation_safe`` predates the task
        # admission wrapper and promises a boolean: ``True`` means its own
        # cancellation-safe cleanup observed caller cancellation after the
        # refund completed. The wrapper's join cancellation is only one half
        # of that contract; preserve an override's completed ``True`` result
        # too. Legacy overrides returning ``None`` remain a normal success.
        return outcome.result is True

    async def _release_rolled_back_child_budget(self, child_name: str) -> bool:
        """Refund a rolled-back spawn's hold now, or defer it to its storage.

        A deferred refund is not a failure (#4328): the rollback does not
        retry it, and the hold stays owned by the child's storage handle.
        The rollback owns and joins a refund admitted now, so it is admitted
        while a terminal drain is sealed (the drain joins the rollback).
        """
        budget_release = self._admit_child_budget_release(child_name, owned=True)
        if budget_release is None:
            return False
        return await self._await_child_budget_release_cancellation_safe(
            budget_release.task,
        )

    async def _release_child_budget_cancellation_safe(self, child_name: str) -> bool:
        """Release one removed child's hold before reporting caller cancellation."""

        admission = OwnedTaskAdmission()
        resource = self._child_budgets.get(child_name)
        try:
            budget_release = create_owned_task(
                self._release_child_budget(child_name),
                name=f"agent_budget_release:{child_name}",
                retain_originals=True, admission=admission,
                retirement_resource=resource,
            )
        except BaseException as opening:
            from kestrel_sovereign._async_ownership import owned_task_admission_error
            accepted = admission.task
            outcome = await await_owned_task(accepted) if accepted is not None else None
            raise execution_finite_error(
                owned_task_admission_error(resource, admission, opening), outcome.error if outcome is not None else None,
                outcome.cancellation if outcome is not None else None,
                retain_originals=True, isolate_control_originals=True,
            )
        return await self._await_child_budget_release_cancellation_safe(budget_release)

    async def spawn_agent(
        self,
        name: str,
        parent_agent: KestrelAgent,
        mandate: SpawnMandate,
    ) -> KestrelAgent:
        """Create a child agent governed by a SpawnMandate.

        The child is created via inception, registered under the parent's
        DID in the parent-child tracking map, and its mandate is stored.

        Args:
            name: Name for the child agent.
            parent_agent: The parent KestrelAgent requesting the spawn.
            mandate: SpawnMandate describing purpose, budget, TTL, etc.

        Returns:
            The newly created and initialized child KestrelAgent.

        Raises:
            ValueError: If an agent with this name already exists or inception fails.
        """
        # The public object is a proposal owned by the caller.  Snapshot it
        # before validation and, critically, before the first await so caller
        # mutation cannot change the signed authority after it was admitted.
        mandate = copy.deepcopy(mandate)
        parent_did = _loaded_agent_did(parent_agent)
        if (
            parent_did is None
            or mandate.parent_did not in _loaded_agent_bound_dids(parent_agent)
        ):
            raise ValueError(
                "Spawn mandate parent DID does not match the requesting agent"
            )
        if mandate.child_did is not None:
            raise ValueError(
                "Spawn mandate child DID must be unset until inception"
            )
        parent_name = self._agent_names.get(parent_did)
        if parent_name is None or self._agents.get(parent_name) is not parent_agent:
            raise ValueError(
                "Spawn parent must be the exact agent registered in this manager"
            )
        # The caller may address a rotated parent by its successor signing DID.
        # New receipts persist the manager's stable routing DID so graph edges,
        # termination, and restart indexes retain one canonical parent key.
        mandate.parent_did = parent_did
        validate_spawn_max_child_depth(mandate.max_child_depth)

        # Subset-of-parent validation (F277): a mandate must only ever RESTRICT
        # the child relative to the parent — it may never grant features the
        # parent lacks or add constitution-weakening constraints. Enforce this
        # before any inception work, so an over-broad mandate is refused rather
        # than silently producing a child with more authority than its parent.
        self._validate_mandate_subset(parent_agent, mandate)

        # Budget precondition (#2113): a positive budget requires a funded parent
        # wallet to hold from, or the ceiling would be advertised-but-unenforced.
        # Validated before any inception work so it is refused rather than
        # producing an uncapped child.
        self._validate_budget_precondition(parent_agent, mandate)

        admission, owns_admission = await self._admit_agent_operation(
            name, kind="spawn"
        )
        assert owns_admission
        # Publish the parent binding before the operation task can run. A
        # terminal descendant fence can now either join this exact task or
        # make its cap admission fail; there is no unclassified middle state.
        admission.spawn_parent = parent_agent
        return await self._run_spawn_operation(
            self._run_admitted_spawn(name, parent_agent, mandate, admission),
            admission, task_name=f"agent_spawn:{admission.canonical_name}",
        )

    async def _run_spawn_operation(
        self, operation: Awaitable[KestrelAgent], admission: AgentOperationAdmission,
        *, task_name: str,
    ) -> KestrelAgent:
        """One entry boundary owns acceptance, unstarted work and name release.

        The child body cannot retire its admission if Task creation, publication
        or its first turn is refused. Inventory the exact accepted Task before
        any await, join it, then retire any admission the body did not reach.
        Neither refusal nor observer withdrawal can create a replacement spawn.
        """
        receipt = OwnedTaskAdmission()
        opening = None
        try:
            task = create_owned_task(operation, name=task_name,
                retain_originals=True, admission=receipt)
        except BaseException as error:
            opening, task = error, receipt.task
        outcome = None
        if task is not None:
            admission.owner_task = admission.spawn_task = task
            outcome = await await_owned_task(task, cancel_on_caller_cancellation=True)
        release_failure = None
        if (self._agent_operations.get(admission.canonical_name) is admission
                or admission.spawn_slot_active):
            try:
                release_failure = await self._retire_spawn_slot_and_admission(
                    admission, spawn_slot_admitted=admission.spawn_slot_active,
                )
            except BaseException as error:
                release_failure = error
        body_failure = outcome.error if outcome is not None else None
        withdrawal = outcome.cancellation if outcome is not None else None
        if (opening is None and body_failure is None and admission.committed
                and not is_execution_control_error(release_failure)):
            # A published child remains published after a successful tail;
            # ordinary post-publication observer C cannot undo that commit.
            if release_failure is None or isinstance(release_failure, asyncio.CancelledError):
                return outcome.result
        errors = (withdrawal, body_failure) if isinstance(body_failure, asyncio.CancelledError) else (body_failure, withdrawal)
        terminal = execution_finite_error(
            opening, *errors, release_failure, retain_originals=True,
            prefer_cancellation=body_failure is None or isinstance(body_failure, asyncio.CancelledError),
            isolate_control_originals=True,
        )
        if terminal is not None:
            raise terminal
        return outcome.result

    async def _run_admitted_spawn(
        self,
        name: str,
        parent_agent: KestrelAgent,
        mandate: SpawnMandate,
        admission: AgentOperationAdmission,
    ) -> KestrelAgent:
        """Own one public spawn through cap retirement and admission release."""

        spawn_slot_admitted = False

        # Spawn caps (#1729): bound runaway spawning. The check + reservation run
        # under the manager lock so concurrent spawn_agent calls can't all read
        # the same count and blow past the cap (codex r2). ``_pending_spawns``
        # counts in-flight spawns whose mandate isn't registered yet.
        try:
            async with self._lock:
                if any(
                    self._terminal_descendant_spawn_fences.get(bound_did)
                    for bound_did in _loaded_agent_bound_dids(parent_agent)
                ):
                    raise RuntimeError(
                        "Spawn refused: parent is in terminal retirement"
                    )
                if any(
                    bound_did in self._non_governing_spawn_lineage
                    for bound_did in _loaded_agent_bound_dids(parent_agent)
                ):
                    raise ValueError(
                        "Spawn refused: unsigned restored lineage does not grant "
                        "delegation authority."
                    )
                in_use = self._spawn_cap_slots_in_use()
                if in_use >= self._max_spawned_agents:
                    raise ValueError(
                        f"Spawn refused: at the spawned-agent cap "
                        f"({self._max_spawned_agents}). Set KESTREL_MAX_SPAWNED_AGENTS to raise."
                    )
                # Depth cap — if the PARENT was itself spawned and its mandate marks
                # it a leaf (max_child_depth <= 0), it may not spawn further.
                parent_name = self._agent_names.get(parent_agent.agent_id)
                if parent_name is None:
                    prepared = self._prepared_agent_names.get(
                        parent_agent.agent_id
                    )
                    if prepared is not None and prepared[1] is parent_agent:
                        parent_name = prepared[0]
                parent_mandate = (
                    self._child_mandates.get(parent_name) if parent_name else None
                )
                admission.spawn_parent_name = parent_name
                admission.spawn_parent_agent = parent_agent
                admission.spawn_parent_mandate = parent_mandate
                if parent_mandate is not None and getattr(
                    parent_mandate, "max_child_depth", 0
                ) <= 0:
                    raise ValueError(
                        f"Spawn refused: parent '{parent_name}' is at its max child depth "
                        f"(mandate max_child_depth={getattr(parent_mandate, 'max_child_depth', 0)})."
                )
                self._pending_spawns += 1
                admission.spawn_slot_active = True
                admission.spawn_slot_terminal = (
                    asyncio.get_running_loop().create_future()
                )
                spawn_slot_admitted = True
            # DECREMENT remaining depth on delegation (codex r2): a non-leaf
            # spawned parent's child must have strictly less depth, regardless of
            # what the caller put in the mandate — otherwise depth never shrinks.
            if parent_mandate is not None:
                allowed = getattr(parent_mandate, "max_child_depth", 0) - 1
                if getattr(mandate, "max_child_depth", 0) > allowed:
                    mandate.max_child_depth = max(allowed, 0)
            return await self._do_spawn(name, parent_agent, mandate, admission)
        finally:
            # Save the body before awaiting the terminal tail: release may
            # independently raise, or finish while observing actual caller C.
            body_failure = sys.exception()
            try:
                release_failure = await self._retire_spawn_slot_and_admission(
                    admission, spawn_slot_admitted=spawn_slot_admitted,
                )
            except BaseException as error:
                release_failure = error
            if release_failure is not None and (
                body_failure is not None
                or is_execution_control_error(release_failure)
                or not isinstance(release_failure, asyncio.CancelledError)
                or (not admission.committed and not admission.rollback_incomplete)
            ):
                raise execution_finite_error(
                    body_failure, release_failure, retain_originals=True,
                    prefer_cancellation=isinstance(body_failure, asyncio.CancelledError),
                    isolate_control_originals=True,
                )

    async def _do_spawn(
        self,
        name: str,
        parent_agent: KestrelAgent,
        mandate: SpawnMandate,
        admission: Optional[AgentOperationAdmission] = None,
    ) -> KestrelAgent:
        """Sign, create, then atomically commit or roll back one child spawn."""
        # A couple of focused feature tests exercise this private seam directly.
        # Give those calls the same named ownership contract as public spawn,
        # rather than preserving a second untracked creation path.
        if admission is None:
            admission, owns_admission = await self._admit_agent_operation(
                name, kind="direct-spawn-test"
            )
            assert owns_admission
            admission.spawn_parent = parent_agent

            async def run_direct_spawn() -> KestrelAgent:
                try:
                    return await self._do_spawn(
                        name, parent_agent, mandate, admission
                    )
                finally:
                    body_failure = sys.exception()
                    try:
                        release_failure = await self._release_agent_operations([admission])
                    except BaseException as error:
                        release_failure = error
                    if release_failure is not None and (
                        body_failure is not None or not admission.committed
                        or is_execution_control_error(release_failure)
                        or not isinstance(release_failure, asyncio.CancelledError)
                    ):
                        raise execution_finite_error(body_failure, release_failure,
                            retain_originals=True, prefer_cancellation=True,
                            isolate_control_originals=True)

            return await self._run_spawn_operation(
                run_direct_spawn(), admission,
                task_name=f"agent_direct_spawn:{admission.canonical_name}",
            )

        assert admission is not None
        admission.spawn_parent = parent_agent
        async with self._lock:
            if any(
                self._terminal_descendant_spawn_fences.get(bound_did)
                for bound_did in _loaded_agent_bound_dids(parent_agent)
            ):
                raise RuntimeError("Spawn refused: parent is in terminal retirement")
        # Refuse authority that was already withdrawn before inception, then
        # re-run the same durable check from ``load_agent`` immediately before
        # hosted child initialization.  The two gates keep both identity
        # creation and wake-capable feature startup behind live parent authority.
        await self._verify_live_spawn_parent_before_child_start(admission)
        # Resolve the parent's signing material now. The final signature is
        # created only after inception returns the child's DID; signing before
        # that point would bind ``child_did=None`` and cannot authorize the
        # identity that was actually born.
        # Hybrid parents (post-rotation ceremony) get an additional
        # ``parent_identity`` arg so the mandate is signed with both
        # Ed25519 and ML-DSA-65; legacy parents fall through to the
        # bare-hex ECDSA path. The parent's runtime identity is set
        # on the agent at startup by KestrelAgent.__init__ (#999).
        # Resolve the child's feature ceiling BEFORE signing so the signed
        # mandate — and the spawned_by edge inception persists from it — records
        # the ACTUAL ceiling, explicit or inherited (#1946). An empty list is a
        # real (empty) allowlist; only ``None`` means "load all".
        explicit_features = getattr(mandate, "features_allowed", None)
        if explicit_features:
            child_features = list(explicit_features)
        else:
            # No explicit allowlist ⇒ inherit the PARENT's feature ceiling, NOT
            # "load all discovered features" (F277 / codex P1). Otherwise a
            # restricted parent could spawn a broader-than-itself child simply by
            # omitting features_allowed. A parent with no resolvable feature set
            # (degenerate/test doubles) falls back to None (load all).
            child_features = sorted(self._parent_feature_names(parent_agent)) or None
            # Persist the INHERITED ceiling onto the mandate so it is durable on
            # the edge and enforced on every boot path (#2226) — not just via
            # this process's config threading. Without this, an inherited-ceiling
            # child persists an empty features_allowed and, on a direct restart
            # outside AgentManager, would escape its ceiling and load everything.
            if child_features:
                mandate.features_allowed = list(child_features)

        parent_private_key = getattr(parent_agent, '_private_key', None)
        parent_identity = getattr(parent_agent, 'identity', None)
        # A hybrid parent (rotated or born-hybrid #2397) signs via its
        # hybrid keypair and needs no legacy private key; a legacy
        # parent signs with its ECDSA key.
        parent_is_hybrid = bool(parent_identity is not None and parent_identity.is_hybrid)
        mandate.parent_signature = None
        child: Optional[KestrelAgent] = None
        prepared_persistent_registration: Optional[
            tuple[str, str, str, LocalAgentConfig]
        ] = None

        async def persist_final_spawn_receipt(candidate: KestrelAgent) -> None:
            """Bind authority and custody before ``load_agent`` publishes."""

            admission.child = candidate
            mandate.child_did = candidate.agent_id
            raw_storage = vars(candidate).get("_raw_storage")
            if raw_storage is None:
                raise RuntimeError(
                    "Spawned child has no durable storage for its signed mandate"
                )
            # A caller-created mandate is only a proposal until the final child
            # DID exists. Establish the signed window at this last prepublication
            # seam so slow inception cannot consume the child's authority TTL.
            proposal_created_at = mandate.created_at
            mandate.created_at = datetime.now(timezone.utc).isoformat()
            mandate.authority_committed = False
            sign_mandate(
                mandate,
                parent_private_key,
                parent_identity=parent_identity if parent_is_hybrid else None,
            )
            graph = getattr(raw_storage, "graph", None)
            if graph is None:
                raise RuntimeError(
                    "Spawned child has no durable graph for its signed mandate"
                )
            properties = mandate.to_edge_properties()
            admission.spawn_receipt_graph = graph
            admission.spawn_receipt_source_id = candidate.agent_id
            admission.spawn_receipt_target_id = parent_agent.agent_id
            admission.spawn_receipt_unsigned_properties = {
                **properties,
                "created_at": proposal_created_at,
                "parent_signature": None,
            }
            vars(candidate)["_persisted_spawn_mandate"] = mandate
            # The candidate completed boot from its unsigned inception edge.
            # Once the final receipt is signed, this operation must own the
            # exact deadline before any registry/graph/budget work can wait.
            arm_host_authority_deadline(candidate, mandate)
            candidate_config = admission.spawn_candidate_config
            if not isinstance(candidate_config, LocalAgentConfig):
                raise RuntimeError(
                    "Spawned child has no local configuration for host authority"
                )
            pending_id = admission.spawn_authority_pending_id
            if pending_id is None:
                raise RuntimeError(
                    "Spawned child has no pre-inception restart denial"
                )
            self._spawn_authority_registry.promote_pending(
                reservation_id=pending_id,
                child_name=name,
                child_did=candidate.agent_id,
                mandate=mandate,
                config=candidate_config,
                proposal_created_at=proposal_created_at,
            )
            admission.spawn_authority_pending_id = None
            admission.spawn_authority_witness_did = candidate.agent_id
            admission.spawn_authority_witness_mandate = copy.deepcopy(mandate)
            # Config-driven selection is also durable before any ready hook or
            # routing publication. The registry repairs this row if the host
            # crashes between the two atomic writes.
            self._persist_spawn_startup_registration(admission)
            signed_deadline = self._spawn_admission_deadline(candidate)
            await self._await_before_spawn_admission_deadline(
                lambda: graph.add_trusted_cross_agent_edge(
                    candidate.agent_id,
                    parent_agent.agent_id,
                    "spawned_by",
                    properties=properties,
                ),
                deadline=signed_deadline,
                phase="signed receipt persistence",
                agent=candidate,
                on_expiry=lambda: self._fence_agent_route(name, candidate),
                admission=admission,
            )
            # Ready hooks are wake-capable and the child becomes routable
            # immediately afterward. Install delegated custody while the
            # candidate is still private so neither hook nor peer traffic can
            # spend through its unrestricted boot wallet.
            await self._await_before_spawn_admission_deadline(
                lambda: self._apply_delegated_budget(
                    name,
                    parent_agent,
                    candidate,
                    mandate,
                    admission=admission,
                ),
                deadline=signed_deadline,
                phase="delegated budget custody",
                agent=candidate,
                on_expiry=lambda: self._fence_agent_route(name, candidate),
                admission=admission,
            )

        admission.before_publish = persist_final_spawn_receipt

        async def revoke_failed_prepublication_receipt(
            candidate: KestrelAgent,
        ) -> None:
            await self._downgrade_uncommitted_spawn_receipt(admission, candidate)

        admission.before_publish_rollback = revoke_failed_prepublication_receipt
        try:
            child = await self.create_agent(
                name,
                parent_did=parent_agent.agent_id,
                features=child_features,
                mandate=mandate,
            )
            admission.child = child
            await self._ensure_spawn_operation_admitted(admission, child)

            if admission.spawn_receipt_graph is None:
                if admission.kind != "direct-spawn-test":
                    raise RuntimeError(
                        "Spawned child reached publication without a durable signed receipt"
                    )
                # Focused compatibility tests exercise this private seam with
                # an in-memory create_agent double, so no durable graph exists
                # to run ``before_publish`` and fill the final DID. Keep that
                # test-only ownership path internally coherent before the
                # lifecycle adopts its mandate; production spawns still fail
                # closed above unless their signed receipt was persisted.
                child_did = _loaded_agent_did(child)
                if child_did is None:
                    raise RuntimeError(
                        "Direct spawn test returned a child without a concrete DID"
                    )
                mandate.child_did = child_did

            # Runtime enforcement (spawn_mandate attach + restricted_tools hook)
            # is applied uniformly in load_agent from the persisted delegation
            # edge (#2137), which already ran for this child inside create_agent.
            parent_did = parent_agent.agent_id
            while True:
                capacity_waiter: asyncio.Future[None] | None = None
                async with self._a2a_lifecycle_lock:
                    async with self._lock:
                        if not self._spawn_operation_is_admitted(admission, child):
                            raise RuntimeError(
                                "Spawn was fenced before its budget and mandate could commit"
                            )
                        if not self._spawn_parent_authority_is_admitted(admission):
                            raise RuntimeError(
                                "Spawn parent authority changed before governance commit"
                            )
                        if (
                            mandate.ttl_seconds > 0
                            and remaining_spawn_ttl_seconds(
                                mandate.created_at,
                                mandate.ttl_seconds,
                            ) <= 0
                        ):
                            raise RuntimeError(
                                "Spawn mandate expired before governance commit"
                            )
                        # A cold load may restore a persisted child while this
                        # spawn is doing inception/provider I/O. Exactly one
                        # pending spawn becomes the rollback loser. Later
                        # contenders wait for that exact reservation to reach a
                        # terminal commit/rollback boundary, rather than all
                        # rejecting against the same transient over-cap count.
                        if admission.kind == "spawn":
                            in_use = self._spawn_cap_slots_in_use()
                            if in_use > self._max_spawned_agents:
                                capacity_waiter = next(
                                    (
                                        waiter
                                        for waiter in self._rejected_spawn_slot_waiters
                                        if waiter is not admission.spawn_slot_terminal
                                        and not waiter.done()
                                    ),
                                    None,
                                )
                                if capacity_waiter is None:
                                    admission.spawn_cap_rejected = True
                                    terminal = admission.spawn_slot_terminal
                                    if terminal is None:
                                        raise RuntimeError(
                                            "Rejected spawn has no cap-slot lifecycle"
                                        )
                                    self._rejected_spawn_slot_waiters.add(terminal)
                                    raise ValueError(
                                        f"Spawn refused: restored authority consumed the "
                                        f"last spawned-agent cap slot "
                                        f"({self._max_spawned_agents})."
                                    )
                            else:
                                if not admission.spawn_slot_active:
                                    raise RuntimeError(
                                        "Spawn cap reservation was lost before commit"
                                    )
                    if (
                        capacity_waiter is None
                        and admission.spawn_parent_mandate is not None
                    ):
                        relations = await self._verified_spawn_relations_under_lease()
                        parent_relation = relations.get(parent_did)
                        if (
                            parent_relation is None
                            or parent_relation[1] != admission.spawn_parent_name
                        ):
                            raise RuntimeError(
                                "Spawned parent durable authority was revoked or expired "
                                "before child governance commit"
                            )
                    if capacity_waiter is None:
                        if mandate.ttl_seconds <= 0:
                            # Durable restart selection is a grant beyond this
                            # process lifetime. Validate and persist it while the
                            # receipt is still provisional, so cancellation or a
                            # host crash cannot expose an active child before the
                            # complete ancestor chain has passed the registry
                            # gate.
                            relations = await self._verified_spawn_relations_under_lease()
                            prepared_persistent_registration = (
                                await self._prepare_persistent_spawn_registration(
                                    admission=admission,
                                    child=child,
                                    mandate=mandate,
                                    verified_relations=relations,
                                )
                            )
                        # Only after provider custody and every governance/cap
                        # check have succeeded may the durable receipt become
                        # authoritative.  The A2A lifecycle writer prevents a
                        # cold restore or DELETE from crossing this two-phase
                        # transition.
                        await self._commit_spawn_receipt_authority(
                            admission,
                            child,
                            mandate,
                            parent_private_key=parent_private_key,
                            parent_identity=(
                                parent_identity if parent_is_hybrid else None
                            ),
                        )
                        if (
                            mandate.ttl_seconds > 0
                            and remaining_spawn_ttl_seconds(
                                mandate.created_at,
                                mandate.ttl_seconds,
                            ) <= 0
                        ):
                            raise RuntimeError(
                                "Spawn mandate expired while its durable receipt committed"
                            )
                        if admission.spawn_parent_mandate is not None:
                            relations = (
                                await self._verified_spawn_relations_under_lease()
                            )
                            parent_relation = relations.get(parent_did)
                            if (
                                parent_relation is None
                                or parent_relation[1] != admission.spawn_parent_name
                            ):
                                raise RuntimeError(
                                    "Spawned parent durable authority was revoked or "
                                    "expired while child receipt committed"
                                )
                            # The parent relation read may itself await durable
                            # storage. Recheck the child's local deadline once
                            # more at the final governance linearization point.
                            if (
                                mandate.ttl_seconds > 0
                                and remaining_spawn_ttl_seconds(
                                    mandate.created_at,
                                    mandate.ttl_seconds,
                                ) <= 0
                            ):
                                raise RuntimeError(
                                    "Spawn mandate expired while its durable receipt committed"
                                )
                        async with self._lock:
                            if not self._spawn_operation_is_admitted(
                                admission, child
                            ):
                                raise RuntimeError(
                                    "Spawn was fenced while its durable receipt committed"
                                )
                            if admission.kind == "spawn":
                                if not admission.spawn_slot_active:
                                    raise RuntimeError(
                                        "Spawn cap reservation was lost before commit"
                                    )
                                self._pending_spawns -= 1
                                admission.spawn_slot_active = False
                                self._resolve_spawn_slot_terminal(admission)
                        if capacity_waiter is None:
                            if (
                                admission.provisional_spawn_authority
                                and self._child_mandates.get(name) is not mandate
                            ):
                                raise RuntimeError(
                                    "Spawn lost its provisional authority before "
                                    "governance commit"
                                )
                            children = self._parent_children.setdefault(
                                parent_did,
                                [],
                            )
                            if name not in children:
                                children.append(name)
                            self._child_mandates[name] = mandate
                            lifecycle = self._ensure_spawn_lifecycle()
                            lifecycle.restore_persisted_child(
                                name,
                                mandate,
                                authority_parent_did=parent_did,
                                arm_ttl=True,
                            )
                            disarm_host_authority_deadline(child)
                            self._persist_spawn_startup_registration(
                                admission,
                            )
                            if prepared_persistent_registration is not None:
                                self._commit_prepared_persistent_spawn_registration(
                                    prepared_persistent_registration,
                                    mandate,
                                )
                            admission.committed = True
                            admission.provisional_spawn_authority = False
                if capacity_waiter is None:
                    break
                if mandate.ttl_seconds <= 0:
                    await asyncio.shield(capacity_waiter)
                    continue
                remaining_ttl = remaining_spawn_ttl_seconds(
                    mandate.created_at,
                    mandate.ttl_seconds,
                )
                if remaining_ttl <= 0:
                    self._fence_agent_route(admission.name, child)
                    raise RuntimeError(
                        "Spawn mandate expired before governance commit"
                    )
                try:
                    await asyncio.wait_for(
                        asyncio.shield(capacity_waiter),
                        timeout=remaining_ttl,
                    )
                except TimeoutError:
                    self._fence_agent_route(admission.name, child)
                    raise RuntimeError(
                        "Spawn mandate expired before governance commit"
                    ) from None

            logger.info(
                f"Spawned child '{name}' (DID: {child.agent_id[:30]}...) "
                f"for parent '{parent_did[:30]}...' — purpose: {mandate.purpose}"
            )
            return child
        except BaseException as spawn_failure:
            if child is None:
                child = admission.child
            if child is not None and not admission.committed:
                cleanup_failure: Optional[BaseException] = None
                cleanup_withdrawal = None
                try:
                    cleanup_result = await self._rollback_uncommitted_spawn(
                        admission, child
                    )
                    if isinstance(cleanup_result, BaseException):
                        cleanup_withdrawal = cleanup_result
                except BaseException as error:
                    cleanup_failure = error
                authority_expired = (
                    vars(child).get("_host_authority_boot_expired") is True
                )
                if authority_expired and _contains_lifecycle_cancellation(
                    spawn_failure
                ):
                    expiry_failure = PersistedSpawnMandateExpiredError(
                        "Persisted spawn mandate expired during active host admission"
                    )
                    retained_spawn_failure: BaseException | None = None
                    if is_execution_control_error(spawn_failure):
                        retained_spawn_failure = spawn_failure
                    elif isinstance(spawn_failure, BaseExceptionGroup):
                        _cancelled, retained_spawn_failure = spawn_failure.split(
                            asyncio.CancelledError
                        )
                    outcomes: list[BaseException] = [expiry_failure]
                    if retained_spawn_failure is not None:
                        outcomes.append(retained_spawn_failure)
                    if cleanup_failure is not None:
                        outcomes.append(cleanup_failure)
                    if cleanup_withdrawal is not None:
                        outcomes.append(cleanup_withdrawal)
                    if len(outcomes) == 1:
                        raise expiry_failure from spawn_failure
                    if any(is_execution_control_error(error) for error in outcomes):
                        raise execution_finite_error(
                            *outcomes, retain_originals=True,
                            isolate_control_originals=True,
                        )
                    _raise_lifecycle_outcomes(
                        "Spawn authority expiry and its owned rollback failed",
                        outcomes,
                    )
                if cleanup_withdrawal is not None or is_execution_control_error(
                    spawn_failure
                ) or is_execution_control_error(cleanup_failure):
                    raise execution_finite_error(
                        spawn_failure, cleanup_withdrawal, cleanup_failure,
                        retain_originals=True, prefer_cancellation=True,
                        isolate_control_originals=True,
                    )
                if cleanup_failure is not None:
                    if isinstance(spawn_failure, asyncio.CancelledError) or isinstance(
                        cleanup_failure, asyncio.CancelledError
                    ):
                        raise BaseExceptionGroup(
                            "Spawn cancellation and its owned rollback failed",
                            [spawn_failure, cleanup_failure],
                        )
                    if isinstance(spawn_failure, Exception) and isinstance(
                        cleanup_failure, Exception
                    ):
                        raise ExceptionGroup(
                            "Spawn and its owned rollback failed",
                            [spawn_failure, cleanup_failure],
                        )
                    raise cleanup_failure
            raise

    async def _commit_spawn_receipt_authority(
        self,
        admission: AgentOperationAdmission,
        child: KestrelAgent,
        mandate: SpawnMandate,
        *,
        parent_private_key: object,
        parent_identity: object | None,
    ) -> None:
        """Promote one pending final-DID receipt after governance admission."""

        graph = admission.spawn_receipt_graph
        if graph is None:
            if admission.kind == "direct-spawn-test":
                return
            raise RuntimeError("Spawn authority receipt witness is unavailable")
        source_id = admission.spawn_receipt_source_id
        target_id = admission.spawn_receipt_target_id
        if not isinstance(source_id, str) or not isinstance(target_id, str):
            raise RuntimeError("Spawn authority receipt witness is incomplete")
        replace_edge = getattr(graph, "add_trusted_cross_agent_edge", None)
        if not callable(replace_edge):
            raise RuntimeError("Spawn authority receipt graph is not writable")

        provisional_mandate = admission.spawn_authority_witness_mandate
        if not isinstance(provisional_mandate, SpawnMandate):
            raise RuntimeError("Provisional host spawn witness is unavailable")
        mandate.authority_committed = True
        sign_mandate(
            mandate,
            parent_private_key,
            parent_identity=parent_identity,
        )
        properties = mandate.to_edge_properties()
        self._spawn_authority_registry.commit_active_receipt(
            child_name=admission.name,
            child_did=source_id,
            expected_mandate=provisional_mandate,
            committed_mandate=mandate,
        )
        admission.spawn_authority_witness_mandate = copy.deepcopy(mandate)
        admission.spawn_receipt_unsigned_properties = {
            **properties,
            "parent_signature": None,
        }
        await self._await_before_spawn_admission_deadline(
            lambda: replace_edge(
                source_id,
                target_id,
                "spawned_by",
                properties=properties,
            ),
            deadline=self._spawn_admission_deadline(child),
            phase="final signed receipt persistence",
            agent=child,
            on_expiry=lambda: self._fence_agent_route(
                admission.name,
                child,
            ),
            admission=admission,
        )
        child._persisted_spawn_mandate = mandate

    def _spawn_operation_is_admitted(
        self, admission: AgentOperationAdmission, child: KestrelAgent
    ) -> bool:
        """Whether this exact child may still commit its spawn bookkeeping.

        Callers hold the A2A lifecycle writer.  Checking the published object
        identity prevents a concurrent DELETE from turning an old child into a
        successful spawn result after it has been withdrawn.
        """

        child_id = _loaded_agent_did(child)
        # ``_do_spawn`` is a long-standing private feature-test seam whose
        # lightweight fake ``create_agent`` deliberately does not publish a
        # runtime child.  Public ``spawn_agent`` is the production path and
        # requires the exact routing/reverse binding before it can commit.
        if admission.kind == "direct-spawn-test" and self._agents.get(
            admission.name
        ) is None:
            return self._operation_is_admitted(admission)
        return (
            self._operation_is_admitted(admission)
            and self._agents.get(admission.name) is child
            and not self._agent_route_is_fenced(admission.name, child)
            and isinstance(child_id, str)
            and self._agent_names.get(child_id) == admission.name
        )

    def _spawn_parent_authority_is_admitted(
        self, admission: AgentOperationAdmission
    ) -> bool:
        """Whether the exact parent registration and authority remain current."""

        parent = admission.spawn_parent_agent
        parent_name = admission.spawn_parent_name
        if parent is None or not isinstance(parent_name, str):
            return admission.kind == "direct-spawn-test"
        parent_did = _loaded_agent_did(parent)
        return (
            isinstance(parent_did, str)
            and self._agents.get(parent_name) is parent
            and self._agent_names.get(parent_did) == parent_name
            and self._child_mandates.get(parent_name)
            is admission.spawn_parent_mandate
        )

    async def _verify_live_spawn_parent_before_child_start(
        self,
        admission: AgentOperationAdmission,
    ) -> None:
        """Re-prove a spawned parent's durable relation before child startup."""

        if admission.kind not in {"spawn", "direct-spawn-test"}:
            return
        parent = admission.spawn_parent_agent
        parent_name = admission.spawn_parent_name
        parent_did = _loaded_agent_did(parent) if parent is not None else None
        if not isinstance(parent_did, str) or not isinstance(parent_name, str):
            # A few private load/admission seams use ``kind="spawn"`` solely
            # to exercise prepublication rollback and carry no parent grant.
            # Public ``spawn_agent`` always captures ``spawn_parent_agent``;
            # a captured parent with a missing name means its root registration
            # was withdrawn in the admission-to-start window and must fail.
            if (
                parent is None
                and parent_name is None
                and admission.spawn_parent_mandate is None
            ):
                return
            raise RuntimeError(
                "Spawned parent authority is unavailable before child initialization"
            )
        async with self.a2a_execution_lease():
            if not self._spawn_parent_authority_is_admitted(admission):
                raise RuntimeError(
                    "Spawned parent authority changed before child initialization"
                )
            # A sovereign root has no incoming spawn mandate, but its exact
            # routing registration is still the authority being spent.  Once
            # that registration is withdrawn, do not let an already-admitted
            # child reach inception or feature startup.
            if admission.spawn_parent_mandate is None:
                return
            relations = await self._verified_spawn_relations_under_lease()
            relation = relations.get(parent_did)
            if relation is None or relation[1] != parent_name:
                raise RuntimeError(
                    "Spawned parent durable authority was revoked or expired before "
                    "child initialization"
                )

    async def _ensure_spawn_operation_admitted(
        self, admission: AgentOperationAdmission, child: KestrelAgent
    ) -> None:
        """Fail a stale spawn before it makes another irreversible mutation."""

        async with self._a2a_lifecycle_lock:
            if not self._spawn_operation_is_admitted(admission, child):
                raise RuntimeError(
                    "Spawn was fenced before its child could commit"
                )

    async def _join_spawn_rollback_phase(
        self, operation: Awaitable, *, phase: str,
        admission: AgentOperationAdmission, withdrawals: list[BaseException],
    ) -> tuple[object, BaseException | None]:
        """Inventory and join one original rollback phase, even before entry."""
        receipt = OwnedTaskAdmission()
        opening = None
        try:
            task = create_owned_task(
                operation, name=f"{phase}:{admission.name}",
                admission=receipt, retain_originals=True,
                retirement_resource=admission,
            )
        except BaseException as error:
            opening, task = error, receipt.task
        outcome = await await_owned_task(task) if task is not None else None
        if outcome is not None and outcome.cancellation is not None:
            withdrawals.append(outcome.cancellation)
        debt = None
        if opening is not None and task is not None:
            debt = RuntimeError("original spawn rollback phase admission failed")
            debt.__cause__ = opening
            debt._kestrel_native_retirement_debts = ((admission, task),)
        failure = execution_finite_error(
            opening, outcome.error if outcome is not None else None, debt,
            retain_originals=True, isolate_control_originals=True,
        )
        return outcome.result if outcome is not None else None, failure

    async def _rollback_uncommitted_spawn(
        self, admission: AgentOperationAdmission, child: KestrelAgent
    ) -> BaseException | bool:
        """Join receipt, roster, runtime and witness in their original order.

        Return actual finite withdrawal evidence after successful rollback,
        never a boolean from which a caller has to manufacture a new C.
        A failed phase retains the existing restrictive cleanup handoff and
        keeps the admission marked incomplete until that owner settles it.
        """
        withdrawals: list[BaseException] = []
        phases = (
            ("rollback_spawn_receipt",
             lambda: self._downgrade_uncommitted_spawn_receipt(admission, child)),
            ("rollback_spawn_startup_roster",
             lambda: self._withdraw_uncommitted_spawn_startup_registration(admission)),
            ("rollback_spawn_runtime",
             lambda: self._rollback_uncommitted_spawn_runtime(admission, child)),
            ("rollback_spawn_authority_witness",
             lambda: self._withdraw_uncommitted_spawn_authority_witness(admission)),
        )
        for phase, operation in phases:
            result, failure = await self._join_spawn_rollback_phase(
                operation(), phase=phase, admission=admission,
                withdrawals=withdrawals,
            )
            if isinstance(result, BaseException):
                withdrawals.append(result)
            if failure is not None:
                admission.rollback_incomplete = True
                handoff_failure = None
                try:
                    handoff = await self._handoff_failed_spawn_cleanup(
                        admission, child, withdrawals=withdrawals,
                    )
                    if isinstance(handoff, BaseException):
                        withdrawals.append(handoff)
                except BaseException as error:
                    handoff_failure = error
                raise execution_finite_error(
                    failure, handoff_failure, *withdrawals, retain_originals=True,
                    isolate_control_originals=True,
                )
        return execution_finite_error(
            *withdrawals, retain_originals=True, prefer_cancellation=True,
            isolate_control_originals=True,
        ) or False

    def _persist_spawn_startup_registration(
        self,
        admission: AgentOperationAdmission,
    ) -> None:
        """Add a prepublication child candidate to a config-driven roster."""

        config_path = self._startup_config_path
        if config_path is None:
            return
        created = admission.spawn_candidate_config
        if not isinstance(created, LocalAgentConfig):
            created = self._created_configs.get(admission.name)
        if not isinstance(created, LocalAgentConfig):
            raise RuntimeError(
                "Spawned child has no local configuration for restart selection"
            )
        current = self._load_startup_config(config_path)
        collision = next(
            (
                existing
                for existing in current.agents
                if existing.casefold() == admission.name.casefold()
            ),
            None,
        )
        if collision is not None:
            if (
                collision == admission.name
                and current.agents[collision] == created
            ):
                admission.spawn_startup_config = copy.deepcopy(created)
                admission.spawn_startup_config_path = config_path
                return
            raise RuntimeError(
                "Spawned child startup registration conflicts with the current "
                f"host roster: {collision!r}"
            )
        current.agents[admission.name] = copy.deepcopy(created)
        type(current).model_validate(current.model_dump())
        current.save(config_path)
        admission.spawn_startup_config = copy.deepcopy(created)
        admission.spawn_startup_config_path = config_path

    async def _withdraw_uncommitted_spawn_startup_registration(
        self,
        admission: AgentOperationAdmission,
    ) -> bool:
        """Remove only the exact startup row written by this failed spawn."""

        expected = admission.spawn_startup_config
        config_path = admission.spawn_startup_config_path
        if expected is None and config_path is None:
            return False
        if not isinstance(expected, LocalAgentConfig) or config_path is None:
            raise RuntimeError("Uncommitted spawn startup witness is incomplete")
        current = self._load_startup_config(config_path)
        stored = current.agents.get(admission.name)
        if stored != expected:
            raise RuntimeError(
                "Refusing to erase a changed spawned-child startup registration"
            )
        del current.agents[admission.name]
        type(current).model_validate(current.model_dump())
        current.save(config_path)
        admission.spawn_startup_config = None
        admission.spawn_startup_config_path = None
        return False

    def _withdraw_committed_spawn_startup_registration(
        self,
        child_name: str,
        *,
        expected_child_did: str,
    ) -> Optional[tuple[Path, str, LocalAgentConfig]]:
        """Remove an exact spawned-child desired-state row before offboarding.

        The public agent DELETE endpoint already removes a witnessed config row
        before destructive cleanup.  ``terminate_child`` is a second destructive
        entry point, so it must perform the same desired-state transition rather
        than leaving a committed spawn row able to recreate the child at boot.
        A runtime-created config is an exact witness.  After restart, bind the
        current row back to the loaded child's durable identity before mutation.
        """

        config_path = self._startup_config_path
        if config_path is None:
            return None
        current = self._load_startup_config(config_path)
        matching = [
            name
            for name in current.agents
            if name.casefold() == child_name.casefold()
        ]
        if len(matching) > 1:
            raise RuntimeError(
                "Spawned-child startup registration is ambiguous; offboarding "
                "was refused"
            )
        if not matching:
            return None
        persisted_name = matching[0]
        stored = current.agents[persisted_name]
        if not isinstance(stored, LocalAgentConfig):
            raise RuntimeError(
                "Spawned child is not a local startup registration"
            )
        created = self._created_configs.get(persisted_name)
        row_is_bound = isinstance(created, LocalAgentConfig) and created == stored
        if not row_is_bound:
            resolved_dir = stored.resolve_data_dir(self._base_data_dir)
            try:
                anchored_did = read_anchor_agent_did_sync(
                    str(resolved_dir),
                    mode=AgentDIDLookupMode.INSPECTION,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Spawned-child startup registration identity is unavailable; "
                    "offboarding was refused"
                ) from exc
            if anchored_did != expected_child_did:
                raise RuntimeError(
                    "Spawned-child startup registration changed identity; "
                    "offboarding was refused"
                )
        del current.agents[persisted_name]
        type(current).model_validate(current.model_dump())
        current.save(config_path)
        return config_path, persisted_name, stored

    def _restore_committed_spawn_startup_registration(
        self,
        witness: tuple[Path, str, LocalAgentConfig],
    ) -> None:
        """Compensate desired state only when destructive cleanup never began."""

        config_path, persisted_name, expected = witness
        current = self._load_startup_config(config_path)
        matching = [
            name
            for name in current.agents
            if name.casefold() == persisted_name.casefold()
        ]
        if matching:
            if len(matching) == 1 and current.agents[matching[0]] == expected:
                return
            raise RuntimeError(
                "Spawned-child startup registration changed during offboarding; "
                "refusing rollback overwrite"
            )
        current.agents[persisted_name] = expected
        type(current).model_validate(current.model_dump())
        current.save(config_path)

    async def _downgrade_uncommitted_spawn_receipt(
        self,
        admission: AgentOperationAdmission,
        child: KestrelAgent,
    ) -> bool:
        """Atomically revoke authority while preserving restrictive lineage."""

        witness_did = admission.spawn_authority_witness_did
        witness_mandate = admission.spawn_authority_witness_mandate
        if witness_did is not None or witness_mandate is not None:
            if not isinstance(witness_did, str) or not isinstance(
                witness_mandate, SpawnMandate
            ):
                raise RuntimeError("Uncommitted host spawn witness is incomplete")
            existing = self._spawn_authority_registry.get(witness_did)
            if (
                existing is None
                or existing.child_name.casefold() != admission.name.casefold()
                or existing.mandate.to_dict() != witness_mandate.to_dict()
            ):
                raise RuntimeError(
                    "Uncommitted host spawn witness changed during rollback"
                )
            # This is the first durable rollback mutation.  A crash after the
            # child edge is downgraded or the startup row is removed must find a
            # terminal intent, never an active witness that attempts repair.
            self._spawn_authority_registry.begin_retirement(
                child_name=admission.name,
                child_did=witness_did,
            )

        graph = admission.spawn_receipt_graph
        source_id = admission.spawn_receipt_source_id
        target_id = admission.spawn_receipt_target_id
        if graph is not None:
            if not isinstance(source_id, str) or not isinstance(target_id, str):
                raise RuntimeError("Uncommitted spawn receipt witness is incomplete")
            unsigned_properties = admission.spawn_receipt_unsigned_properties
            if unsigned_properties is None:
                raise RuntimeError("Uncommitted spawn receipt rollback is incomplete")
            replace_edge = getattr(graph, "add_trusted_cross_agent_edge", None)
            if not callable(replace_edge):
                raise RuntimeError("Spawn receipt graph cannot revoke its authority")
            await replace_edge(
                source_id,
                target_id,
                "spawned_by",
                properties=unsigned_properties,
            )
            admission.spawn_receipt_graph = None
            admission.spawn_receipt_source_id = None
            admission.spawn_receipt_target_id = None
            admission.spawn_receipt_unsigned_properties = None
            async with self._lock:
                persisted = vars(child).get("_persisted_spawn_mandate")
                if isinstance(persisted, SpawnMandate):
                    unsigned_created_at = unsigned_properties.get("created_at")
                    if unsigned_created_at is not None and not isinstance(
                        unsigned_created_at, str
                    ):
                        raise RuntimeError(
                            "Uncommitted spawn proposal timestamp is unavailable"
                        )
                    replacement = {"parent_signature": None}
                    if isinstance(unsigned_created_at, str):
                        replacement["created_at"] = unsigned_created_at
                    vars(child)["_persisted_spawn_mandate"] = replace(
                        persisted, **replacement
                    )
                child_id = _loaded_agent_did(child)
                if isinstance(child_id, str) and child_id:
                    self._withdraw_restored_spawn_authority(
                        admission.name,
                        child_id,
                    )
                    self._non_governing_spawn_lineage.update(
                        _loaded_agent_bound_dids(child)
                    )

        # Either lifecycle custody committed (success path) or signed authority
        # has now been durably denied and locally revoked (this rollback path).
        # Do not leave the temporary watchdog able to cancel later cleanup.
        disarm_host_authority_deadline(child)

        return False

    async def _withdraw_uncommitted_spawn_authority_witness(
        self,
        admission: AgentOperationAdmission,
    ) -> bool:
        """Settle the witness after desired state and runtime are durably gone."""

        witness_did = admission.spawn_authority_witness_did
        witness_mandate = admission.spawn_authority_witness_mandate
        if witness_did is not None or witness_mandate is not None:
            if not isinstance(witness_did, str) or not isinstance(
                witness_mandate, SpawnMandate
            ):
                raise RuntimeError("Uncommitted host spawn witness is incomplete")
            existing = self._spawn_authority_registry.get(witness_did)
            if existing is not None:
                if (
                    existing.child_name.casefold() != admission.name.casefold()
                    or existing.mandate.to_dict() != witness_mandate.to_dict()
                ):
                    raise RuntimeError(
                        "Uncommitted host spawn witness changed during rollback"
                    )
                if existing.active:
                    # A non-discoverable private runtime may have no terminal
                    # marker to retain. Runtime cleanup has already completed,
                    # so its still-active prepublication witness can be erased.
                    self._spawn_authority_registry.withdraw_active(
                        child_name=admission.name,
                        child_did=witness_did,
                        mandate=witness_mandate,
                    )
                # Retiring/retired witnesses are durable restart denials. Keep
                # that tombstone; only release this admission's cleanup handle.
            admission.spawn_authority_witness_did = None
            admission.spawn_authority_witness_mandate = None
        return False

    async def _rollback_uncommitted_spawn_runtime(
        self, admission: AgentOperationAdmission, child: KestrelAgent,
    ) -> BaseException | bool:
        """Retire the original runtime/hold and return actual withdrawals."""
        withdrawals: list[BaseException] = []

        async def phase(operation, label):
            return await self._join_spawn_rollback_phase(
                operation, phase=label, admission=admission,
                withdrawals=withdrawals,
            )

        def raise_failures(*failures):
            terminal = execution_finite_error(
                *failures, *withdrawals, retain_originals=True,
                isolate_control_originals=True,
            )
            if terminal is not None:
                raise terminal

        def retain_no_hosted_cancellation(failure):
            reconciled = _uncommitted_spawn_not_hosted_cancellation(failure)
            if reconciled:
                withdrawals.extend(
                    item for item in _explicit_control_chain(failure)
                    if isinstance(item, asyncio.CancelledError)
                )
            return reconciled is not None

        if admission.unpublished_cleanup_deferred_to_spawn:
            _result, failure = await phase(
                self._discard_unpublished_initialized_agent(admission.name, child),
                "rollback_private_spawn_shutdown",
            )
            if failure is not None:
                raise_failures(failure)
            result, failure = await phase(
                self._offboard_agent_runtime_namespace(
                    child, name=admission.name, withdrawals=withdrawals,
                ),
                "rollback_private_spawn_offboard",
            )
            if failure is not None:
                raise_failures(failure)
            _nested_cancelled, nested_failure = result
            if nested_failure is not None and not retain_no_hosted_cancellation(nested_failure):
                raise_failures(nested_failure)
            _result, failure = await phase(
                self._release_rolled_back_child_budget(admission.name),
                "rollback_private_spawn_budget",
            )
            if failure is not None:
                raise_failures(failure)
            child_id = _loaded_agent_did(child)
            if not isinstance(child_id, str) or not child_id:
                raise RuntimeError(
                    "Rejected spawned candidate has no stable identity to retire"
                )
            self.record_expired_spawn_retirement(
                admission.name, expected_child_did=child_id,
            )
            admission.unpublished_cleanup_deferred_to_spawn = False
        else:
            descendant_failure = None
            child_id = _loaded_agent_did(child)
            if isinstance(child_id, str) and child_id:
                _result, descendant_failure = await phase(
                    self.terminate_children(child_id, offboard_runtime=True),
                    "rollback_spawn_descendants",
                )
                if descendant_failure is not None and retain_no_hosted_cancellation(descendant_failure):
                    descendant_failure = None
            already_stopped = (
                self.get_agent(admission.name) is None
                and self._releases().deferred(admission.name)
            )
            failure = None
            if already_stopped:
                # An earlier attempt stopped it; register what that removal
                # would have released on its storage handle (#4328).
                self._admit_child_budget_release(admission.name, agent_id=child_id)
                if isinstance(child_id, str) and child_id:
                    async with self._lock:
                        self._start_agent_runtime_offboarding_identity(
                            name=admission.name,
                            agent_id=child_id,
                            config=self._created_configs.get(admission.name),
                            retire_persistent_registration=(
                                self._has_exact_persistent_spawn_registration(
                                    admission.name, child_id,
                                )
                            ),
                        )
            else:
                _result, failure = await phase(
                    self.remove_agent(
                        admission.name, offboard_runtime=True,
                        _spawn_rollback_admission=admission,
                    ),
                    "rollback_uncommitted_spawn",
                )
            if (
                isinstance(failure, RuntimeOffboardingRetainedError)
                and failure.cleanup_pending
                and self._releases().deferred_runtime_removal(admission.name)
            ):
                # The child is stopped and its runtime removal is registered
                # on its storage handle: deferred, not failed. A retry would
                # only find it deferred again (#4328).
                failure = None
            if failure is not None and not retain_no_hosted_cancellation(failure):
                if isinstance(failure, (RuntimeOffboardingRetainedError, RuntimeOffboardingNotPerformedError)):
                    admission.rollback_incomplete = True
                raise_failures(failure, descendant_failure)
            result, failure = await phase(
                self._child_runtime_or_delegated_hold_is_live(admission.name),
                "rollback_uncommitted_spawn_inspect",
            )
            if failure is not None:
                raise_failures(failure, descendant_failure)
            child_live, hold_live = result
            if child_live or hold_live:
                admission.rollback_incomplete = True
                live_resources = ", ".join(
                    resource for resource, is_live in (
                        ("routable child", child_live),
                        ("delegated budget hold", hold_live),
                    ) if is_live
                )
                raise_failures(RuntimeError(
                    f"Rollback of uncommitted spawn {admission.name!r} "
                    f"did not remove its live {live_resources}"
                ), descendant_failure)
            if not isinstance(child_id, str) or not child_id:
                raise RuntimeError(
                    "Rejected spawned candidate has no stable identity to retire"
                )
            self.record_expired_spawn_retirement(
                admission.name, expected_child_did=child_id,
            )
            if descendant_failure is not None:
                raise_failures(descendant_failure)
        return execution_finite_error(
            *withdrawals, retain_originals=True, prefer_cancellation=True,
            isolate_control_originals=True,
        ) or False

    async def _handoff_failed_spawn_cleanup(
        self,
        admission: AgentOperationAdmission,
        child: KestrelAgent,
        *, withdrawals: list[BaseException] | None = None,
    ) -> BaseException | bool:
        """Retain an ambiguous receipt and its live storage until revocation.

        This is the last-resort owner after a prepublication receipt write or a
        published spawn's later governance commit failed. It deliberately
        retries the idempotent restrictive replacement before withdrawing the
        exact runtime through the rollback path appropriate to its publication
        state. A durable backend outage remains visible in the quarantine
        registry and keeps the routing name reserved instead of abandoning
        signed power.

        The manager state lock is the admission boundary shared with the drain
        seal. A drain joins already-admitted spawns before sealing, so this
        spawn must not reacquire the drain lock that its joining owner holds.
        A defensive gate handles any already-sealed direct drain without
        creating an unregistered task behind its snapshot. A spawn cap slot
        transfers to the retained task at the same boundary and is released
        only after the child runtime and delegated hold are both gone.

        Returns actual finite withdrawal evidence after completing admission.
        """

        slot_transferred = False

        async def revoke_then_shutdown() -> None:
            from kestrel_sovereign.execution_custody import (
                execution_observer_cancellations,
            )
            outcomes: list[BaseException] = []
            control: BaseException | None = None

            async def retry_restrictive_phase(operation, description):
                nonlocal control
                while True:
                    try:
                        return await operation()
                    except Exception as error:
                        # Keep the existing restrictive retry, but retain native
                        # evidence before it can be erased by later success.
                        # Reuse the bounded reducer, never a raw retry history.
                        if is_execution_control_error(error):
                            for observation in execution_observer_cancellations(error):
                                if all(observation is not previous for previous in outcomes):
                                    outcomes.append(observation)
                            control = _merge_manager_cleanup_control(control, error)
                            self._quarantined_shutdown_control = _merge_manager_cleanup_control(
                                vars(self).get("_quarantined_shutdown_control"), error,
                            )
                        logger.exception(
                            "Failed spawn %s remains pending for %r",
                            description,
                            admission.name,
                        )
                        await asyncio.sleep(1.0)

            try:
                while admission.spawn_receipt_graph is not None:
                    await retry_restrictive_phase(
                        lambda: self._downgrade_uncommitted_spawn_receipt(admission, child),
                        "receipt revocation",
                    )
                while (
                    admission.spawn_startup_config is not None
                    or admission.spawn_startup_config_path is not None
                ):
                    await retry_restrictive_phase(
                        lambda: self._withdraw_uncommitted_spawn_startup_registration(admission),
                        "startup-roster withdrawal",
                    )
                retirement = await retry_restrictive_phase(
                    lambda: self._rollback_uncommitted_spawn_runtime(admission, child),
                    "runtime cleanup",
                )
                if isinstance(retirement, BaseException):
                    outcomes.append(retirement)
                while (
                    admission.spawn_authority_witness_did is not None
                    or admission.spawn_authority_witness_mandate is not None
                ):
                    await retry_restrictive_phase(
                        lambda: self._withdraw_uncommitted_spawn_authority_witness(admission),
                        "authority-witness settlement",
                    )

                if slot_transferred:
                    async with self._lock:
                        if self._pending_spawns <= 0:
                            raise RuntimeError(
                                "Quarantined spawn cap ownership underflowed"
                            )
                        self._pending_spawns -= 1
                        self._resolve_spawn_slot_terminal(admission)
            except BaseException as error:
                raise execution_observation_error(control, *outcomes, error)
            if control is not None or outcomes:
                raise execution_observation_error(control, *outcomes)

        observed = withdrawals if withdrawals is not None else []
        cleanup: asyncio.Task[None] | None = None
        admission_failure: BaseException | None = None
        while True:
            acquired = False

            async def acquire_manager_lock():
                nonlocal acquired
                await self._lock.acquire()
                acquired = True

            wait_for_open: asyncio.Event | None = None
            try:
                _result, acquire_failure = await self._join_spawn_rollback_phase(
                    acquire_manager_lock(), phase="failed_spawn_cleanup_admission",
                    admission=admission, withdrawals=observed,
                )
                if acquire_failure is not None:
                    raise _lifecycle_boundary_error(
                        "Unable to admit failed spawn cleanup", acquire_failure,
                    )
                if self._quarantined_shutdown_handoffs_sealed:
                    wait_for_open = self._quarantined_shutdown_handoffs_open
                else:
                    cleanup_receipt = OwnedTaskAdmission()
                    try:
                        cleanup = create_owned_task(
                            revoke_then_shutdown(),
                            name=f"failed_spawn_receipt_cleanup:{admission.name}",
                            admission=cleanup_receipt, retain_originals=True,
                            retirement_resource=admission,
                        )
                        self._retain_quarantined_cleanup(
                            name=admission.name,
                            agent_id=_loaded_agent_did(child) or "<unknown>",
                            task=cleanup,
                        )
                    except BaseException as exc:
                        # The task has not had an event-loop turn while this
                        # code holds the lock. Cancel it before leaving the
                        # admission boundary so an unregistered cleanup can
                        # never escape.
                        cleanup = cleanup_receipt.task
                        if cleanup is not None:
                            cleanup.cancel()
                        admission_failure = exc
                    else:
                        if admission.spawn_slot_active:
                            slot_transferred = True
                            admission.spawn_slot_active = False
                        else:
                            # Governance commit may already have converted the
                            # pending reservation into a projected mandate.
                            # Receipt downgrade removes that projection, so a
                            # still-live cleanup needs one replacement slot.
                            self._pending_spawns += 1
                            slot_transferred = True
            finally:
                if acquired:
                    self._lock.release()
            if wait_for_open is None:
                break
            _result, wait_failure = await self._join_spawn_rollback_phase(
                wait_for_open.wait(), phase="failed_spawn_cleanup_wait_for_drain",
                admission=admission, withdrawals=observed,
            )
            if wait_failure is not None:
                raise _lifecycle_boundary_error(
                    "Unable to wait for failed spawn cleanup admission", wait_failure,
                )

        if admission_failure is not None:
            cleanup_failure = None
            debt = None
            if cleanup is not None:
                joined = await await_owned_task(cleanup)
                cleanup_failure = joined.error
                if joined.cancellation is not None:
                    observed.append(joined.cancellation)
                debt = RuntimeError("original spawn cleanup publication failed")
                debt.__cause__ = admission_failure
                debt._kestrel_native_retirement_debts = ((admission, cleanup),)
            raise execution_finite_error(
                admission_failure, cleanup_failure, debt, *observed,
                retain_originals=True, isolate_control_originals=True,
            )
        return execution_finite_error(
            *observed, retain_originals=True, prefer_cancellation=True,
            isolate_control_originals=True,
        ) or False

    async def _child_runtime_or_delegated_hold_is_live(
        self, child_name: str
    ) -> tuple[bool, bool]:
        """Read the authoritative child routing and delegated-hold state."""

        async with self._lock:
            return (
                self._agents.get(child_name) is not None,
                # A hold whose refund is registered on the child's storage
                # handle is owned by that release, not left behind (#4328).
                child_name in self._child_budgets
                and not self._stopped_with_deferred_refund(child_name),
            )

    def _prune_child_relationship_and_mandate(
        self, parent_did: str, child_name: str
    ) -> None:
        """Forget one fully removed child from parent spawn-cap bookkeeping."""

        mandate = self._child_mandates.get(child_name)
        from kestrel_sovereign.spawn.lifecycle import SpawnedAgentLifecycle

        lifecycle = getattr(self, "_lifecycle", None)
        if isinstance(lifecycle, SpawnedAgentLifecycle):
            lifecycle.retire_persisted_child(
                child_name,
                expected_child_did=(
                    mandate.child_did if isinstance(mandate, SpawnMandate) else None
                ),
            )
        children = self._parent_children.get(parent_did)
        if children is not None:
            try:
                children.remove(child_name)
            except ValueError:
                pass
            if not children:
                self._parent_children.pop(parent_did, None)
        self._child_mandates.pop(child_name, None)

    def _retire_persistent_spawn_registration(
        self,
        name: str,
        expected_agent_id: str,
    ) -> None:
        """Retire one exact reservation after runtime offboarding succeeded."""

        canonical_name = self._canonical_agent_name(name)
        registration = self._persistent_spawn_registrations.get(canonical_name)
        if registration is not None and registration[1] == expected_agent_id:
            registered_name = registration[0]
            parent_witness = self._persistent_spawn_parent_dids.get(
                canonical_name
            )
            self._persistent_spawn_registrations.pop(canonical_name, None)
            self._persistent_spawn_parent_dids.pop(canonical_name, None)
            self._persistent_spawn_mandates.pop(canonical_name, None)
            self._persistent_spawn_configs.pop(canonical_name, None)
            if (
                parent_witness is not None
                and parent_witness[0] == expected_agent_id
                and self._agents.get(registered_name) is None
                and registered_name not in self._child_budgets
                and not self._quarantined_cleanup_name_is_reserved(canonical_name)
            ):
                self._prune_child_relationship_and_mandate(
                    parent_witness[1],
                    registered_name,
                )
        self._persistent_spawn_offboarding.discard(
            (canonical_name, expected_agent_id)
        )

    def _has_exact_persistent_spawn_registration(
        self,
        name: str,
        expected_agent_id: Optional[str],
    ) -> bool:
        """Whether destructive cleanup owns this exact retained reservation."""

        if not isinstance(expected_agent_id, str) or not expected_agent_id:
            return False
        registration = self._persistent_spawn_registrations.get(
            self._canonical_agent_name(name)
        )
        return registration is not None and registration[1] == expected_agent_id

    def _remember_persistent_spawn_config(
        self,
        name: str,
        agent_id: Optional[str],
        config: LocalAgentConfig,
    ) -> None:
        """Retain exact cold-offboarding input for a verified registration."""

        if not isinstance(agent_id, str) or not agent_id:
            return
        canonical_name = self._canonical_agent_name(name)
        registration = self._persistent_spawn_registrations.get(canonical_name)
        if registration is not None and registration[1] == agent_id:
            self._persistent_spawn_configs[canonical_name] = (agent_id, config)

    def _persistent_spawn_cleanup_child_did(
        self,
        *,
        parent_did: str,
        child_name: str,
    ) -> Optional[str]:
        """Return exact persistent cleanup custody, never peer authority."""

        canonical_name = self._canonical_agent_name(child_name)
        registration = self._persistent_spawn_registrations.get(canonical_name)
        if registration is None:
            return None
        registered_name, child_did = registration
        parent_witness = self._persistent_spawn_parent_dids.get(canonical_name)
        mandate = self._persistent_spawn_mandates.get(canonical_name)
        if (
            parent_witness != (child_did, parent_did)
            or not isinstance(mandate, SpawnMandate)
            or mandate.ttl_seconds > 0
            or not mandate.parent_signature
            or not mandate.authority_committed
            or mandate.child_did != child_did
            or mandate.parent_did != parent_did
        ):
            return None
        return child_did

    def persistent_spawn_cleanup_child_did(
        self,
        *,
        parent_did: str,
        child_name: str,
    ) -> Optional[str]:
        """Expose exact retained cleanup custody without granting authority."""

        return self._persistent_spawn_cleanup_child_did(
            parent_did=parent_did,
            child_name=child_name,
        )

    def _persistent_spawn_cleanup_children(
        self,
        parent_did: str,
    ) -> tuple[tuple[str, str], ...]:
        """List cold persistent children retained solely for teardown."""

        children: list[tuple[str, str]] = []
        for registered_name, child_did in self._persistent_spawn_registrations.values():
            if (
                self._persistent_spawn_cleanup_child_did(
                    parent_did=parent_did,
                    child_name=registered_name,
                )
                == child_did
            ):
                children.append((registered_name, child_did))
        return tuple(
            sorted(children, key=lambda item: (item[0].casefold(), item[0], item[1]))
        )

    def persistent_spawn_cleanup_children(
        self,
        *,
        parent_did: str,
    ) -> tuple[tuple[str, str], ...]:
        """Expose retained restart/offboarding custody, never peer authority."""

        return self._persistent_spawn_cleanup_children(parent_did)

    def _registry_spawn_cleanup_witnesses(
        self,
        parent_did: str,
        *,
        excluded_child_names: set[str] | None = None,
    ) -> tuple[SpawnAuthorityWitness, ...]:
        """Verify host witnesses usable only to tear down exact descendants.

        A crash after the host commits the signed witness but before agent
        authority preflight projects the ordinary relationship maps leaves
        the registry as the sole restart rail.  That rail must participate in
        parent teardown or it becomes an undeletable descendant.  It is not a
        peer-governance source: require the requested parent to be loaded,
        bind its live key to the signed receipt, and expose the witness only to
        cleanup callers below. Cleanup custody deliberately survives later
        governance withdrawal; it can remove authority but never grant it.
        """

        if not isinstance(parent_did, str) or not parent_did:
            return ()
        parent_candidates: list[KestrelAgent] = []
        candidate_ids: set[int] = set()
        for candidate in (
            *self._agents.values(),
            *_STANDALONE_AUTHORITY_ROOTS.get(),
        ):
            if id(candidate) in candidate_ids:
                continue
            candidate_ids.add(id(candidate))
            if parent_did in _loaded_agent_bound_dids(candidate):
                parent_candidates.append(candidate)
        if len(parent_candidates) > 1:
            raise SpawnAuthorityGraphError(
                "Host spawn cleanup has an ambiguous parent identity"
            )
        if not parent_candidates:
            return ()
        parent = parent_candidates[0]
        parent_bound_dids = _loaded_agent_bound_dids(parent)
        excluded = excluded_child_names or set()
        candidates = tuple(
            witness
            for witness in self.active_spawn_authority_witnesses()
            if witness.parent_did in parent_bound_dids
            and self._canonical_agent_name(witness.child_name)
            not in excluded
        )
        if not candidates:
            return ()
        parent_state = vars(parent)
        private_key = parent_state.get("_private_key")
        public_key_getter = getattr(private_key, "public_key", None)
        public_key = public_key_getter() if callable(public_key_getter) else None
        parent_identity = parent_state.get("identity")
        if public_key is None and parent_identity is not None:
            legacy_keypair = getattr(parent_identity, "legacy_keypair", None)
            public_key = getattr(legacy_keypair, "public_key", None)

        witnesses: list[SpawnAuthorityWitness] = []
        names_seen: set[str] = set()
        for witness in candidates:
            mandate = witness.mandate
            canonical_name = self._canonical_agent_name(witness.child_name)
            if canonical_name in names_seen:
                raise SpawnAuthorityGraphError(
                    "Host spawn cleanup has ambiguous child routing names"
                )
            names_seen.add(canonical_name)
            if (
                isinstance(mandate, SpawnMandate)
                and not mandate.authority_committed
            ):
                # A live spawn admission or crash reconciler still owns this
                # provisional denial. It is not yet a parent capability.
                continue
            if (
                not isinstance(mandate, SpawnMandate)
                or not mandate.parent_signature
                or mandate.parent_did != witness.parent_did
                or mandate.child_did != witness.child_did
            ):
                raise SpawnAuthorityGraphError(
                    "Host spawn cleanup witness is not exact committed authority"
                )
            if not verify_mandate(
                mandate,
                public_key,
                parent_identity=parent_identity,
            ):
                raise SpawnAuthorityGraphError(
                    "Host spawn cleanup witness has an invalid mandate"
                )
            witnesses.append(witness)
        return tuple(
            sorted(
                witnesses,
                key=lambda witness: (
                    witness.child_name.casefold(),
                    witness.child_name,
                    witness.child_did,
                ),
            )
        )

    def _registry_spawn_cleanup_witness(
        self,
        *,
        parent_did: str,
        child_name: str,
    ) -> Optional[SpawnAuthorityWitness]:
        """Return one exact verified registry-only cleanup capability."""

        canonical_name = self._canonical_agent_name(child_name)
        return next(
            (
                witness
                for witness in self._registry_spawn_cleanup_witnesses(parent_did)
                if self._canonical_agent_name(witness.child_name) == canonical_name
            ),
            None,
        )

    def registry_spawn_cleanup_children(
        self,
        *,
        parent_did: str,
    ) -> tuple[tuple[str, str], ...]:
        """Expose exact verified registry-only cleanup custody for host tools.

        This is deliberately narrower than the authority query: the returned
        witnesses can make a child visible and admit explicit destructive
        offboarding, but cannot authorize ordinary child control.
        """

        return tuple(
            (witness.child_name, witness.child_did)
            for witness in self._registry_spawn_cleanup_witnesses(parent_did)
        )

    def _persistent_spawn_cleanup_config(
        self,
        name: str,
        expected_agent_id: str,
    ) -> Optional[LocalAgentConfig]:
        """Return config only when it is bound to the exact cold child DID."""

        canonical_name = self._canonical_agent_name(name)
        recorded = self._persistent_spawn_configs.get(canonical_name)
        if recorded is not None and recorded[0] == expected_agent_id:
            return recorded[1]
        registration = self._persistent_spawn_registrations.get(canonical_name)
        config = self._created_configs.get(name)
        if (
            registration is not None
            and registration[1] == expected_agent_id
            and isinstance(config, LocalAgentConfig)
        ):
            return config
        return None

    async def _prune_child_tracking_if_fully_removed(
        self, parent_did: str, child_name: str
    ) -> bool:
        """Prune a parent edge only after every child cleanup owner is gone."""

        async with self._lock:
            child_live = self._agents.get(child_name) is not None
            hold_live = child_name in self._child_budgets
            quarantined_cleanup_live = self._quarantined_cleanup_name_is_reserved(
                self._canonical_agent_name(child_name)
            ) or self._releases().reserves(child_name)
            persistent_cleanup_live = (
                self._persistent_spawn_cleanup_child_did(
                    parent_did=parent_did,
                    child_name=child_name,
                )
                is not None
            )
            if (
                child_live
                or hold_live
                or quarantined_cleanup_live
                or persistent_cleanup_live
            ):
                return False
            self._prune_child_relationship_and_mandate(parent_did, child_name)
            return True

    def _record_destructive_child_retirement(
        self,
        child_name: str,
        *,
        child_id: Optional[str],
        startup_registration: Optional[tuple[Path, str, LocalAgentConfig]],
    ) -> None:
        """Deny rediscovery after a destructive removal reaches terminal state."""

        if not isinstance(child_id, str) or not child_id:
            return
        retirement_config = (
            startup_registration[2]
            if startup_registration is not None
            else self._created_configs.get(child_name)
        )
        self.record_expired_spawn_retirement(
            child_name,
            expected_child_did=child_id,
            data_dir=(
                retirement_config.resolve_data_dir(self._base_data_dir)
                if isinstance(retirement_config, LocalAgentConfig)
                else None
            ),
        )
        self._created_configs.pop(child_name, None)

    async def await_child_termination_reconciliation(
        self,
        parent_did: str,
        child_name: str,
        *,
        withdrawals: Optional[list[BaseException]] = None,
    ) -> tuple[bool, bool]:
        """Join this child's deferred cleanup before terminal retirement.

        ``terminate_child`` is intentionally bounded and may return after a
        slow shutdown or delegated refund has moved to quarantine.  A TTL
        owner has a stricter boundary: it must not publish the durable
        retirement marker until every cleanup owner for that exact child has
        settled and the parent edge is actually pruned.  Join only matching
        reapers, preserve cancellation until ownership is reconciled, and
        leave failed cleanup fail-closed in the quarantine reservation.

        Returns ``(reconciled, cancellation_observed)``.
        """

        if not isinstance(parent_did, str) or not parent_did:
            raise TypeError("parent DID must be a non-empty string")
        if not isinstance(child_name, str) or not child_name:
            raise TypeError("child name must be a non-empty string")
        retained_name = _bounded_shutdown_metadata(
            self._canonical_agent_name(child_name)
        )
        cancelled = False
        cleanup_failed = False
        originals = []
        withdrawals = [] if withdrawals is None else withdrawals

        try:
            while True:
                records = tuple(
                    record
                    for record in self._quarantined_shutdown_reapers.values()
                    if record.canonical_agent_name == retained_name
                )
                if not records:
                    break
                for record in records:
                    join_cancelled, failure = await _collect_lifecycle_task_completion(
                        record.task, withdrawals=withdrawals,
                    )
                    if record.publication_error is not None:
                        originals.append(record.publication_error)
                    self._observe_quarantined_cleanup_completion(record, record.task)
                    cancelled = cancelled or join_cancelled
                    if failure is not None:
                        cleanup_failed = True
                        originals.append(failure)

                # Completion callbacks collapse live tasks into bounded history or
                # unsafe evidence. Yield through the cancellation-safe join so the
                # next ownership snapshot cannot spin on a completed live record.
                callback_yield = asyncio.create_task(asyncio.sleep(0))
                yield_cancelled, yield_failure = await _collect_lifecycle_task_completion(
                    callback_yield, withdrawals=withdrawals,
                )
                cancelled = cancelled or yield_cancelled
                if yield_failure is not None:
                    originals.append(yield_failure)
                if any(is_execution_control_error(error) or not _is_lifecycle_terminal_outcome(error)
                       for error in originals):
                    raise execution_observation_error(*originals, *withdrawals)
                if yield_failure is not None:
                    raise _lifecycle_boundary_error(
                        "Unable to observe quarantined child cleanup completion", yield_failure,
                    )
                if cleanup_failed:
                    logger.error(
                        "Deferred cleanup failed for child %r; TTL retirement "
                        "remains reserved for operator reconciliation",
                        child_name,
                    )
                    return False, cancelled

            reconciliation = asyncio.create_task(
                self._prune_child_tracking_if_fully_removed(parent_did, child_name),
                name=f"ttl_termination_reconcile:{child_name}",
            )
            reconciliation_cancelled, reconciliation_failure = (
                await _collect_lifecycle_task_completion(reconciliation, withdrawals=withdrawals)
            )
            cancelled = cancelled or reconciliation_cancelled
            if reconciliation_failure is not None:
                originals.append(reconciliation_failure)
                if any(is_execution_control_error(error) for error in originals):
                    raise execution_observation_error(*originals, *withdrawals)
                raise _lifecycle_boundary_error(
                    "Unable to reconcile deferred child cleanup", reconciliation_failure,
                )
            return bool(reconciliation.result()), cancelled
        except BaseException as error:
            originals.append(error)
            raise
        finally:
            # Every exit, including ordinary refusal/observation failure,
            # consults the existing bounded conservative private witness.
            control = vars(self).get("_quarantined_shutdown_control")
            retained_control = (
                control if is_execution_control_error(control)
                and self._quarantined_cleanup_name_is_reserved(retained_name) else None
            )
            if retained_control is not None or any(
                is_execution_control_error(error) or not _is_lifecycle_terminal_outcome(error)
                for error in originals
            ):
                raise execution_observation_error(retained_control, *originals, *withdrawals)

    async def _prune_all_fully_removed_child_tracking(self) -> None:
        """Reconcile completed child removals at a serialized lifecycle boundary.

        A bounded ``remove_agent`` may return after handing shutdown and/or a
        delegated refund to quarantine.  Its parent edge is deliberately kept
        while that reaper owns the name. Direct removal and the terminal drain
        both call this helper while holding the A2A lifecycle boundary, which
        excludes same-name admission between this check and pruning.
        """

        async with self._lock:
            for parent_did, children in tuple(self._parent_children.items()):
                for child_name in tuple(children):
                    child_live = self._agents.get(child_name) is not None
                    hold_live = child_name in self._child_budgets
                    quarantined_cleanup_live = (
                        self._quarantined_cleanup_name_is_reserved(
                            self._canonical_agent_name(child_name)
                        )
                        or self._releases().reserves(child_name)
                    )
                    persistent_cleanup_live = (
                        self._persistent_spawn_cleanup_child_did(
                            parent_did=parent_did,
                            child_name=child_name,
                        )
                        is not None
                    )
                    if not (
                        child_live
                        or hold_live
                        or quarantined_cleanup_live
                        or persistent_cleanup_live
                    ):
                        self._prune_child_relationship_and_mandate(
                            parent_did, child_name
                        )

    async def _reconcile_fully_removed_child_tracking(
        self, *, withdrawals: Optional[list[BaseException]] = None,
    ) -> bool:
        """Own child-tracking reconciliation through repeated cancellation."""

        from kestrel_sovereign.execution_custody import execution_observation_error
        admission, opening = OwnedTaskAdmission(), None
        observed = withdrawals if withdrawals is not None else []
        try:
            create_owned_task(
                self._prune_all_fully_removed_child_tracking(),
                name="agent_manager:reconcile_removed_child_tracking",
                retain_originals=True, admission=admission,
            )
        except BaseException as error:
            opening = error
        cancelled, failure = False, None
        if admission.task is not None:
            cancelled, failure = await await_lifecycle_task_completion(admission.task, withdrawals=observed)
        failure = execution_observation_error(opening, failure, *(observed if opening is not None or failure is not None else ()))
        if failure is not None:
            raise failure
        return cancelled

    async def _join_admitted_spawn_operations(
        self,
        *, withdrawals: Optional[list[BaseException]] = None,
    ) -> tuple[bool, list[BaseException]]:
        """Join every spawn admitted before the shutdown registration fence.

        A plain create/load has no child hold or mandate to commit after the
        fleet sweep; its captured epoch prevents publication once shutdown
        reopens for later operations.  A spawn is different: it can resume from
        an already-published child into budget/mandate commit, so shutdown joins
        that full operation before it snapshots live routing.  The spawn's own
        failure is not independently a fleet failure: surviving runtime state
        is what the subsequent sweep authoritatively reports.
        """

        cancelled = False
        failures: list[BaseException] = []
        observed: set[str] = set()
        current_task = asyncio.current_task()
        while True:
            async with self._lock:
                operations = tuple(
                    operation
                    for operation in self._agent_operations.values()
                    if operation.kind in {"spawn", "direct-spawn-test"}
                    and operation.spawn_task is not None
                    and operation.spawn_task is not current_task
                )
            pending = [
                operation
                for operation in operations
                if operation.canonical_name not in observed
            ]
            if not pending:
                return cancelled, failures
            for operation in pending:
                observed.add(operation.canonical_name)
                task = operation.spawn_task
                assert task is not None
                try:
                    join_cancelled, failure = await await_lifecycle_task_completion(
                        task, withdrawals=withdrawals,
                    )
                except BaseException as error:
                    if not is_execution_control_error(error):
                        raise
                    join_cancelled, failure = False, error
                cancelled = cancelled or join_cancelled
                # A spawn owns its rollback until this join.  Ordinary spawn
                # failures are represented by the authoritative state swept
                # below, but a BaseExceptionGroup preserves cancellation plus
                # a rollback failure and cannot be allowed to abort that
                # sweep.  Defer it so the terminal report retains both facts
                # after every live agent has received cleanup.
                if failure is not None and is_execution_control_error(failure):
                    failures.append(failure)
                elif isinstance(failure, BaseExceptionGroup) and not isinstance(
                    failure, Exception
                ):
                    expected, unexpected = failure.split(
                        (asyncio.CancelledError, Exception)
                    )
                    if unexpected is not None:
                        raise unexpected
                    assert expected is not None
                    failures.append(expected)
                elif failure is not None and not isinstance(
                    failure, (Exception, asyncio.CancelledError)
                ):
                    raise failure

    async def begin_terminal_descendant_spawn_fence(
        self,
        parent_did: str,
    ) -> TerminalDescendantSpawnFence:
        """Join earlier child spawns and exclude later ones until settlement.

        ``spawn_parent`` is attached to an admission before its task becomes
        runnable, so the manager-lock snapshot sees every operation admitted
        before this fence.  The spawn cap admission checks the same lock and
        refuses operations admitted afterward.
        """

        if not isinstance(parent_did, str) or not parent_did:
            raise ValueError("terminal descendant spawn fence requires a parent DID")
        async with self._lock:
            self._next_terminal_descendant_spawn_fence_nonce += 1
            token = TerminalDescendantSpawnFence(
                parent_did=parent_did,
                nonce=self._next_terminal_descendant_spawn_fence_nonce,
            )
            self._terminal_descendant_spawn_fence_members[token.nonce] = set()

        joined_spawns: set[asyncio.Future[object]] = set()
        failures, withdrawals = [], []
        try:
            while True:
                async with self._lock:
                    members = self._terminal_descendant_spawn_fence_members[token.nonce]
                    durable_by_parent: dict[
                        str, dict[str, tuple[str, SpawnMandate]]
                    ] = {}
                    for witness in self.unsettled_spawn_authority_witnesses():
                        if (
                            not isinstance(witness.child_name, str)
                            or not witness.child_name
                            or not isinstance(witness.child_did, str)
                            or not witness.child_did
                            or not isinstance(witness.parent_did, str)
                            or not witness.parent_did
                            or not isinstance(witness.mandate, SpawnMandate)
                            or witness.mandate.child_did != witness.child_did
                            or witness.mandate.parent_did != witness.parent_did
                        ):
                            raise RuntimeError(
                                "Refusing terminal descendant fence with invalid "
                                "durable authority"
                            )
                        siblings = durable_by_parent.setdefault(
                            witness.parent_did,
                            {},
                        )
                        previous = siblings.get(witness.child_did)
                        if previous is not None and (
                            self._canonical_agent_name(previous[0])
                            != self._canonical_agent_name(witness.child_name)
                        ):
                            raise RuntimeError(
                                "Refusing terminal descendant fence with conflicting "
                                "durable authority"
                            )
                        siblings[witness.child_did] = (
                            witness.child_name,
                            witness.mandate,
                        )
                    discovered = {parent_did}
                    discovered_names: dict[str, str] = {}
                    pending = [parent_did]
                    while pending:
                        descendant_parent_did = pending.pop()
                        candidates = dict(
                            durable_by_parent.get(descendant_parent_did, {})
                        )
                        for child_name in self._parent_children.get(
                            descendant_parent_did, ()
                        ):
                            mandate = self._child_mandates.get(child_name)
                            child_did = (
                                mandate.child_did
                                if isinstance(mandate, SpawnMandate)
                                else None
                            )
                            if not isinstance(child_did, str) or not child_did:
                                child = self._get_agent_for_lifecycle(child_name)
                                child_did = _loaded_agent_did(child)
                            if not isinstance(child_did, str) or not child_did:
                                raise RuntimeError(
                                    "Refusing terminal descendant fence without "
                                    "stable descendant authority"
                                )
                            durable = candidates.get(child_did)
                            if durable is not None and (
                                self._canonical_agent_name(durable[0])
                                != self._canonical_agent_name(child_name)
                            ):
                                raise RuntimeError(
                                    "Refusing terminal descendant fence with "
                                    "conflicting authority"
                                )
                            candidates[child_did] = (child_name, mandate)
                        for child_did, (child_name, _mandate) in candidates.items():
                            known_did = discovered_names.get(
                                self._canonical_agent_name(child_name)
                            )
                            if known_did is not None and known_did != child_did:
                                raise RuntimeError(
                                    "Refusing terminal descendant fence with "
                                    "conflicting authority"
                                )
                            if child_did in discovered:
                                raise RuntimeError(
                                    "Refusing terminal descendant fence with "
                                    "cyclic authority"
                                )
                            discovered_names[
                                self._canonical_agent_name(child_name)
                            ] = child_did
                            discovered.add(child_did)
                            pending.append(child_did)
                    for discovered_did in discovered - members:
                        self._terminal_descendant_spawn_fences.setdefault(
                            discovered_did, set()
                        ).add(token.nonce)
                    members.update(discovered)
                    current_task = asyncio.current_task()
                    earlier_spawns = tuple(
                        admission.spawn_task
                        for admission in self._agent_operations.values()
                        if admission.kind in {"spawn", "direct-spawn-test"}
                        and admission.spawn_task is not None
                        and admission.spawn_task is not current_task
                        and admission.spawn_task not in joined_spawns
                        and admission.spawn_parent is not None
                        and bool(
                            members.intersection(
                                _loaded_agent_bound_dids(admission.spawn_parent)
                            )
                        )
                    )
                if not earlier_spawns:
                    break
                for spawn_task in earlier_spawns:
                    joined_spawns.add(spawn_task)
                    _cancelled, failure = await _collect_lifecycle_task_completion(
                        spawn_task, withdrawals=withdrawals,
                    )
                    if failure is not None and (is_execution_control_error(failure)
                                                or not _is_lifecycle_terminal_outcome(failure)):
                        failures.append(failure)
            if failures or withdrawals:
                raise execution_observation_error(*failures, *withdrawals)
        except BaseException as error:
            failures.append(error)
            try:
                self.end_terminal_descendant_spawn_fence(token)
            except BaseException as unwind_error:
                failures.append(unwind_error)
            raise execution_observation_error(*failures, *withdrawals)
        return token

    def end_terminal_descendant_spawn_fence(
        self,
        token: TerminalDescendantSpawnFence,
    ) -> None:
        """Release exactly one terminal descendant-spawn exclusion lease."""

        if not isinstance(token, TerminalDescendantSpawnFence):
            raise TypeError("terminal descendant spawn fence token is invalid")
        members = self._terminal_descendant_spawn_fence_members.pop(token.nonce, None)
        if members is None:
            raise RuntimeError("terminal descendant spawn fence is not active")
        for parent_did in members:
            owners = self._terminal_descendant_spawn_fences.get(parent_did)
            if owners is None or token.nonce not in owners:
                raise RuntimeError("terminal descendant spawn fence is corrupt")
            owners.remove(token.nonce)
            if not owners:
                self._terminal_descendant_spawn_fences.pop(parent_did, None)

    def get_children(self, parent_did: str) -> list[str]:
        """Return the verified runtime projection for display/reconciliation.

        This synchronous cache is not an authority predicate. Mutation paths
        must use :meth:`get_authoritative_children`, which reconstructs and
        re-verifies the signed graph before granting control.
        """
        return list(self._parent_children.get(parent_did, []))

    async def _verified_spawn_relations(self) -> dict[str, tuple[str, str]]:
        """Revalidate one authority snapshot under the topology reader lease."""

        async with self.a2a_execution_lease():
            return await self._verified_spawn_relations_under_lease()

    async def _verified_spawn_relations_under_lease(
        self,
    ) -> dict[str, tuple[str, str]]:
        """Return ``child_did -> (parent_did, child_name)`` after revalidation."""

        from kestrel_sovereign.spawn.mandate import verify_mandate
        from kestrel_sovereign.spawn.mandate_reload import read_spawn_mandate

        relations: dict[str, tuple[str, str]] = {}
        authority_ceiling_inputs: dict[str, tuple[KestrelAgent, SpawnMandate]] = {}
        signed_spawn_child_dids: set[str] = set()
        names_seen: set[str] = set()
        for child_name, mandate in sorted(
            self._child_mandates.items(),
            key=lambda item: (item[0].casefold(), item[0]),
        ):
            canonical_name = self._canonical_agent_name(child_name)
            if canonical_name in names_seen:
                raise SpawnAuthorityGraphError(
                    "Signed spawn authority has ambiguous child routing names"
                )
            names_seen.add(canonical_name)
            if (
                not isinstance(mandate, SpawnMandate)
                or not mandate.parent_signature
                or not mandate.authority_committed
                or not isinstance(mandate.child_did, str)
                or not mandate.child_did
            ):
                # Unsigned legacy projections remain attribution/restriction
                # data only and cannot enter the authority graph.
                continue
            # Record the identity before expiry/revocation filtering. A loaded
            # agent with a committed signed spawn receipt is not a sovereign
            # root merely because its incoming edge has since expired. Any of
            # its descendants require that incoming relation to remain valid.
            signed_spawn_child_dids.add(mandate.child_did)

            child = self.get_agent(child_name)
            if child is not None:
                child_did = _loaded_agent_did(child)
                if child_did != mandate.child_did:
                    raise SpawnAuthorityGraphError(
                        "Signed spawn authority child DID does not match routing"
                    )
                storage = vars(child).get("storage") or vars(child).get(
                    "_raw_storage"
                )
                if storage is None:
                    raise SpawnAuthorityGraphError(
                        "Signed spawn authority child has no durable receipt store"
                    )
                try:
                    durable = await read_spawn_mandate(storage, child_did)
                except Exception as error:
                    raise SpawnAuthorityGraphError(
                        "Signed spawn authority durable receipt is unreadable"
                    ) from error
                if (
                    durable is None
                    or not durable.parent_signature
                    or not durable.authority_committed
                ):
                    # Another host may revoke or downgrade the edge while this
                    # process still has a cache projection. Absence is the
                    # immediate absence of authority.
                    continue
                if (
                    durable.parent_signature != mandate.parent_signature
                    or durable._signable_payload() != mandate._signable_payload()
                ):
                    raise SpawnAuthorityGraphError(
                        "Signed spawn authority durable receipt changed after publication"
                    )
                mandate = durable

            parent_candidates: list[KestrelAgent] = []
            parent_candidate_ids: set[int] = set()
            for candidate in (
                *self._agents.values(),
                *_STANDALONE_AUTHORITY_ROOTS.get(),
            ):
                if id(candidate) in parent_candidate_ids:
                    continue
                parent_candidate_ids.add(id(candidate))
                parent_candidates.append(candidate)
            parent_matches = [
                candidate
                for candidate in parent_candidates
                if mandate.parent_did in _loaded_agent_bound_dids(candidate)
            ]
            if len(parent_matches) > 1:
                raise SpawnAuthorityGraphError(
                    "Signed spawn authority has an ambiguous parent identity"
                )
            if not parent_matches:
                continue
            parent = parent_matches[0]
            parent_did = _loaded_agent_did(parent)
            if not isinstance(parent_did, str) or not parent_did:
                raise SpawnAuthorityGraphError(
                    "Signed spawn authority parent has no stable DID"
                )
            parent_state = vars(parent)
            private_key = parent_state.get("_private_key")
            public_key_getter = getattr(private_key, "public_key", None)
            public_key = public_key_getter() if callable(public_key_getter) else None
            parent_identity = parent_state.get("identity")
            if public_key is None and parent_identity is not None:
                legacy_keypair = getattr(
                    parent_identity, "legacy_keypair", None
                )
                public_key = getattr(legacy_keypair, "public_key", None)
            if not verify_mandate(
                mandate,
                public_key,
                parent_identity=parent_identity,
            ):
                raise SpawnAuthorityGraphError(
                    "Signed spawn authority contains an invalid mandate"
                )
            if (
                mandate.ttl_seconds > 0
                and remaining_spawn_ttl_seconds(
                    mandate.created_at,
                    mandate.ttl_seconds,
                )
                <= 0
            ):
                # Expiry withdraws governance authority immediately even when
                # lifecycle teardown is delayed or refused. The manager-owned
                # finalizer below retains a separate cleanup-only capability.
                continue
            if child is None:
                retained_did = self._delegated_hold_child_agent_id(child_name)
                if retained_did is not None and retained_did != mandate.child_did:
                    raise SpawnAuthorityGraphError(
                        "Signed spawn authority child DID conflicts with cleanup custody"
                    )
                if (
                    retained_did is None
                    and not self._quarantined_cleanup_name_is_reserved(
                        canonical_name
                    )
                ):
                    # A completed removal can leave a cache entry until its
                    # reconciliation tail runs. It is not a controllable child.
                    continue

            prior = relations.get(mandate.child_did)
            relation = (parent_did, child_name)
            if prior is not None and prior != relation:
                raise SpawnAuthorityGraphError(
                    "Signed spawn authority assigns one child DID more than once"
                )
            relations[mandate.child_did] = relation
            authority_ceiling_inputs[mandate.child_did] = (parent, mandate)

        # Withdraw every branch whose spawned parent no longer has an active
        # incoming relation. This reaches a fixed point so grandchildren cannot
        # survive merely because their immediate edge still verifies. Genuine
        # roots are absent from signed_spawn_child_dids and remain valid.
        while True:
            disconnected = {
                child_did
                for child_did, (parent_did, _name) in relations.items()
                if parent_did in signed_spawn_child_dids
                and parent_did not in relations
            }
            if not disconnected:
                break
            for child_did in disconnected:
                relations.pop(child_did, None)
                authority_ceiling_inputs.pop(child_did, None)

        # Validate the complete graph before returning even one edge. A query
        # must never grant a safe-looking branch beside a corrupt cycle.
        parent_by_child = {
            child_did: parent_did
            for child_did, (parent_did, _name) in relations.items()
        }
        for child_did in sorted(parent_by_child):
            cursor = child_did
            visited: set[str] = set()
            while cursor in parent_by_child:
                if cursor in visited:
                    raise SpawnAuthorityGraphError(
                        "Signed spawn authority contains a cycle"
                    )
                visited.add(cursor)
                cursor = parent_by_child[cursor]
        for parent, mandate in authority_ceiling_inputs.values():
            try:
                self._validate_restored_mandate_ceiling(parent, mandate)
            except RuntimeError as error:
                raise SpawnAuthorityGraphError(str(error)) from error
        return relations

    async def get_authoritative_children(self, parent_did: str) -> list[str]:
        """Return deterministic direct children proven by signed receipts."""

        if not isinstance(parent_did, str) or not parent_did:
            return []
        relations = await self.get_authoritative_spawn_relations()
        return sorted(
            (
                child_name
                for _child_did, (relation_parent, child_name) in relations.items()
                if relation_parent == parent_did
            ),
            key=lambda name: (name.casefold(), name),
        )

    async def get_authoritative_descendants(
        self,
        parent_did: str,
    ) -> list[str]:
        """Return deterministic breadth-first descendant names, cycle-safe."""

        if not isinstance(parent_did, str) or not parent_did:
            return []
        relations = await self._verified_spawn_relations()
        by_parent: dict[str, list[tuple[str, str]]] = {}
        for child_did, (relation_parent, child_name) in relations.items():
            by_parent.setdefault(relation_parent, []).append((child_did, child_name))
        for children in by_parent.values():
            children.sort(key=lambda item: (item[1].casefold(), item[1], item[0]))

        descendants: list[str] = []
        queue = list(by_parent.get(parent_did, ()))
        visited: set[str] = set()
        while queue:
            child_did, child_name = queue.pop(0)
            if child_did in visited:
                raise SpawnAuthorityGraphError(
                    "Signed spawn authority contains a repeated descendant"
                )
            visited.add(child_did)
            descendants.append(child_name)
            queue.extend(by_parent.get(child_did, ()))
        return descendants

    async def get_authoritative_stop_descendants(
        self,
        parent_did: str,
    ) -> list[AuthoritativeStopDescendant]:
        """Return every signed descendant DID addressable by cooperative Stop.

        Ordinary relationship mutations require a live governance projection.
        Stop is different: an active host witness must keep a cold or
        replica-owned descendant on the andon rail.  This query therefore
        extends the live verified graph with active, committed, signed restart
        witnesses while still binding every edge to its exact child DID.
        """

        if not isinstance(parent_did, str) or not parent_did:
            return []
        async with self.authoritative_descendant_lease(parent_did) as descendants:
            return list(descendants)

    @asynccontextmanager
    async def authoritative_descendant_lease(
        self,
        parent_did: str,
    ) -> AsyncIterator[tuple[AuthoritativeStopDescendant, ...]]:
        """Yield ``parent_did``'s signed descendants while the lease is held.

        The one descendant query (the one Stop's cascade reads), kept open so
        a caller can authorize and commit under the same topology execution
        lease that spawn, terminate, and mandate withdrawal serialize on: no
        such mutation can land between "is my descendant" and the caller's
        write (#3168). The lease is not reentrant against a queued writer, so
        the body must not call back into another lease-taking query.
        """

        if not isinstance(parent_did, str) or not parent_did:
            raise ValueError("a descendant query needs a concrete parent DID")
        async with self.a2a_execution_lease():
            live_relations = await self._verified_spawn_relations_under_lease()
            yield tuple(
                await self._authoritative_stop_descendants_under_lease(
                    parent_did,
                    live_relations,
                )
            )

    async def _authoritative_stop_descendants_under_lease(
        self,
        parent_did: str,
        live_relations: Mapping[str, tuple[str, str]],
    ) -> list[AuthoritativeStopDescendant]:
        """Extend a verified live graph with exact active restart witnesses."""

        from kestrel_sovereign.identity.runtime_identity import load_agent_identity
        from kestrel_sovereign.identity.signing import get_key_id
        from kestrel_sovereign.spawn.scoped_constitution import ScopedConstitution

        try:
            records = self._spawn_authority_registry.records()
        except Exception as error:
            raise SpawnAuthorityGraphError(
                "Durable Stop descendant authority registry is unreadable"
            ) from error

        witnesses: dict[str, SpawnAuthorityWitness] = {}
        for witness in records:
            mandate = witness.mandate
            if (
                not isinstance(mandate, SpawnMandate)
                or mandate.child_did != witness.child_did
                or mandate.parent_did != witness.parent_did
            ):
                raise SpawnAuthorityGraphError(
                    "Durable Stop descendant witness has mismatched identity"
                )
            prior = witnesses.setdefault(witness.child_did, witness)
            if prior != witness:
                raise SpawnAuthorityGraphError(
                    "Durable Stop descendant graph repeats a child DID"
                )

        relations = dict(live_relations)
        restart_witnesses: dict[str, SpawnAuthorityWitness] = {}
        for witness in records:
            mandate = witness.mandate
            if (
                not witness.active
                or not mandate.parent_signature
                or not mandate.authority_committed
                or (
                    mandate.ttl_seconds > 0
                    and remaining_spawn_ttl_seconds(
                        mandate.created_at,
                        mandate.ttl_seconds,
                    )
                    <= 0
                )
            ):
                continue
            child = self.get_agent(witness.child_name)
            if child is not None:
                # The live verifier re-read the child-owned durable receipt.
                # Its withdrawal dominates an older active host witness.
                live = relations.get(witness.child_did)
                if live is None:
                    continue
                if (
                    live[0] != witness.parent_did
                    or self._canonical_agent_name(live[1])
                    != self._canonical_agent_name(witness.child_name)
                ):
                    raise SpawnAuthorityGraphError(
                        "Live and restart Stop descendant authority disagree"
                    )
                continue
            prior = relations.get(witness.child_did)
            relation = (witness.parent_did, witness.child_name)
            if prior is not None and prior != relation:
                raise SpawnAuthorityGraphError(
                    "Stop descendant authority assigns one child DID more than once"
                )
            relations[witness.child_did] = relation
            restart_witnesses[witness.child_did] = witness

        parent_by_child = {
            child_did: relation_parent
            for child_did, (relation_parent, _name) in relations.items()
        }
        for child_did in sorted(parent_by_child):
            cursor = child_did
            visited: set[str] = set()
            while cursor in parent_by_child:
                if cursor in visited:
                    raise SpawnAuthorityGraphError(
                        "Durable Stop descendant authority contains a cycle"
                    )
                visited.add(cursor)
                cursor = parent_by_child[cursor]

        loaded_candidates: list[KestrelAgent] = []
        candidate_ids: set[int] = set()
        for candidate in (*self._agents.values(), *_STANDALONE_AUTHORITY_ROOTS.get()):
            if id(candidate) in candidate_ids:
                continue
            candidate_ids.add(id(candidate))
            loaded_candidates.append(candidate)
        cold_identities: dict[str, object] = {}

        async def verifier_for(
            parent_id: str,
        ) -> tuple[object | None, object | None, KestrelAgent | None]:
            loaded = [
                candidate
                for candidate in loaded_candidates
                if parent_id in _loaded_agent_bound_dids(candidate)
            ]
            if len(loaded) > 1:
                raise SpawnAuthorityGraphError(
                    "Stop descendant authority has an ambiguous parent identity"
                )
            if loaded:
                parent = loaded[0]
                state = vars(parent)
                private_key = state.get("_private_key")
                public_key_getter = getattr(private_key, "public_key", None)
                public_key = (
                    public_key_getter() if callable(public_key_getter) else None
                )
                identity = state.get("identity")
                if public_key is None and identity is not None:
                    legacy_keypair = getattr(identity, "legacy_keypair", None)
                    public_key = getattr(legacy_keypair, "public_key", None)
                return public_key, identity, parent

            parent_witness = witnesses.get(parent_id)
            if parent_witness is None or not parent_witness.active:
                raise SpawnAuthorityGraphError(
                    "Stop descendant authority has no verifiable parent identity"
                )
            identity = cold_identities.get(parent_id)
            if identity is None:
                try:
                    storage_dir = parent_witness.config.resolve_data_dir(
                        self._base_data_dir
                    )
                    anchored_did = await read_anchor_agent_did(
                        str(storage_dir),
                        mode=AgentDIDLookupMode.INSPECTION,
                    )
                    legacy_key_id = (
                        None
                        if anchored_did.startswith("did:web:")
                        else get_key_id(anchored_did)
                    )
                    identity = await asyncio.to_thread(
                        load_agent_identity,
                        legacy_key_id,
                        storage_dir=storage_dir,
                    )
                except Exception as error:
                    raise SpawnAuthorityGraphError(
                        "Stop descendant cold parent identity is unreadable"
                    ) from error
                if parent_id not in _identity_bound_dids(anchored_did, identity):
                    raise SpawnAuthorityGraphError(
                        "Stop descendant cold parent identity does not match its DID"
                    )
                cold_identities[parent_id] = identity
            legacy_keypair = getattr(identity, "legacy_keypair", None)
            return getattr(legacy_keypair, "public_key", None), identity, None

        by_parent: dict[str, list[tuple[str, str]]] = {}
        for child_did, (relation_parent, child_name) in relations.items():
            by_parent.setdefault(relation_parent, []).append((child_did, child_name))
        for children in by_parent.values():
            children.sort(key=lambda item: (item[1].casefold(), item[1], item[0]))

        descendants: list[AuthoritativeStopDescendant] = []
        queue = list(by_parent.get(parent_did, ()))
        visited: set[str] = set()
        while queue:
            child_did, child_name = queue.pop(0)
            if child_did in visited:
                raise SpawnAuthorityGraphError(
                    "Durable Stop descendant authority repeats a descendant"
                )
            visited.add(child_did)
            witness = restart_witnesses.get(child_did)
            if witness is not None:
                public_key, identity, loaded_parent = await verifier_for(
                    witness.parent_did
                )
                if not verify_mandate(
                    witness.mandate,
                    public_key,
                    parent_identity=identity,
                ):
                    raise SpawnAuthorityGraphError(
                        "Durable Stop descendant witness has an invalid signature"
                    )
                try:
                    if loaded_parent is not None:
                        self._validate_restored_mandate_ceiling(
                            loaded_parent,
                            witness.mandate,
                        )
                    else:
                        parent_witness = witnesses[witness.parent_did]
                        scoped = ScopedConstitution(
                            base_constitution="",
                            additional_constraints=(
                                witness.mandate.additional_constraints or {}
                            ),
                            features_allowed=list(
                                witness.mandate.features_allowed or []
                            ),
                            parent_features=set(
                                parent_witness.mandate.features_allowed or []
                            ),
                        )
                        valid, message = scoped.validate_constraints()
                        if not valid:
                            raise RuntimeError(message)
                        allowed_depth = parent_witness.mandate.max_child_depth - 1
                        if (
                            allowed_depth < 0
                            or witness.mandate.max_child_depth > allowed_depth
                        ):
                            raise RuntimeError(
                                "Persisted spawn mandate exceeds its parent's depth ceiling"
                            )
                except RuntimeError as error:
                    raise SpawnAuthorityGraphError(str(error)) from error
            descendants.append(
                AuthoritativeStopDescendant(
                    routing_name=child_name,
                    agent_id=child_did,
                )
            )
            queue.extend(by_parent.get(child_did, ()))
        return descendants

    async def get_authoritative_spawn_relations(
        self,
    ) -> dict[str, tuple[str, str]]:
        """Return one verified relation snapshot for read-only tree rendering."""

        return dict(await self._verified_spawn_relations())

    def get_mandate(self, child_name: str) -> Optional[SpawnMandate]:
        """Get the SpawnMandate for a child agent."""
        return self._child_mandates.get(child_name)

    async def terminate_child(
        self,
        parent_did: str,
        child_name: str,
        *,
        offboard_runtime: bool = False,
        _unregistered_persistent_spawn_expected_agent_id: Optional[str] = None,
    ) -> bool:
        """Terminate a specific child agent and its descendants.

        Removes the child from the parent-child map, terminates any
        grandchildren (cascading), then shuts down the child itself.

        Args:
            parent_did: DID of the parent agent.
            child_name: Name of the child to terminate.
            offboard_runtime: Explicit destructive intent. The compatibility
                default stops/unpublishes the child while retaining its
                isolated runtime for restart; only an approved deprovisioning
                path may set this true.

        Returns:
            True if the child was found and terminated.
        """
        relations = await self.get_authoritative_spawn_relations()
        authority_child_did = next(
            (
                child_did
                for child_did, (relation_parent, relation_name) in relations.items()
                if relation_parent == parent_did and relation_name == child_name
            ),
            None,
        )
        lifecycle = vars(self).get("_lifecycle")
        tracked_child = getattr(type(lifecycle), "tracked_child_did", None)
        lifecycle_tracked_child_did = (
            tracked_child(
                lifecycle,
                parent_did=parent_did,
                child_name=child_name,
            )
            if callable(tracked_child)
            else None
        )
        cleanup_authority = getattr(
            type(lifecycle), "cleanup_authority_child_did", None
        )
        lifecycle_cleanup_child_did = (
            cleanup_authority(
                lifecycle,
                parent_did=parent_did,
                child_name=child_name,
            )
            if callable(cleanup_authority)
            else None
        )
        persistent_cleanup_child_did = self._persistent_spawn_cleanup_child_did(
            parent_did=parent_did,
            child_name=child_name,
        )
        registry_cleanup_witness = (
            self._registry_spawn_cleanup_witness(
                parent_did=parent_did,
                child_name=child_name,
            )
            if offboard_runtime
            and authority_child_did is None
            and lifecycle_cleanup_child_did is None
            and persistent_cleanup_child_did is None
            else None
        )
        registry_cleanup_child_did = (
            registry_cleanup_witness.child_did
            if registry_cleanup_witness is not None
            else None
        )
        exact_witnesses = tuple(
            witness
            for witness in (
                authority_child_did,
                lifecycle_cleanup_child_did,
                persistent_cleanup_child_did,
                registry_cleanup_child_did,
                _unregistered_persistent_spawn_expected_agent_id,
                lifecycle_tracked_child_did,
            )
            if witness is not None
        )
        if len(set(exact_witnesses)) > 1:
            raise ValueError(
                "Termination witnesses do not name one exact child identity; "
                "removal was refused."
            )
        cleanup_child_did = (
            lifecycle_cleanup_child_did
            or persistent_cleanup_child_did
            or registry_cleanup_child_did
        )
        if authority_child_did is None and cleanup_child_did is None:
            return False
        if type(offboard_runtime) is not bool:
            raise TypeError("offboard_runtime must be a bool")
        if self.get_agent(child_name) is None and self._releases().deferred(child_name):
            # An earlier removal already stopped this child; what is left of
            # it is registered on its storage handle and runs once that lets
            # go (#4328). It is not a failed termination.
            child_did = authority_child_did or cleanup_child_did
            if offboard_runtime and isinstance(child_did, str) and child_did:
                async with self._lock:
                    self._start_agent_runtime_offboarding_identity(
                        name=child_name,
                        agent_id=child_did,
                        config=(
                            self._persistent_spawn_cleanup_config(child_name, child_did)
                            or self._created_configs.get(child_name)
                        ),
                        retire_persistent_registration=True,
                    )
            logger.warning(
                "Child %r is already stopped; its resources are released once "
                "its storage lets go.",
                child_name,
            )
            return True

        terminal_outcomes: list[BaseException] = []

        # Cascade: terminate grandchildren first. A retained runtime tree is a
        withdrawals: list[BaseException] = []
        # Every settlement and compensation contributes to this SAME finite
        # call. A True cancellation flag is never a replacement for its cause.
        # terminal offboarding outcome, not permission to abandon later
        # siblings or the now-stopped parent. Preserve it for the caller after
        # every reachable lifecycle target has received its teardown attempt.
        child_agent = self.get_agent(child_name)
        expected_child_did = (
            authority_child_did
            or cleanup_child_did
            or _unregistered_persistent_spawn_expected_agent_id
            or lifecycle_tracked_child_did
        )
        child_id = _loaded_agent_did(child_agent) if child_agent is not None else None
        if expected_child_did is not None:
            if child_agent is not None and child_id != expected_child_did:
                raise ValueError(
                    "Termination authority does not match the exact loaded agent; "
                    "removal was refused."
                )
        if registry_cleanup_witness is not None and child_agent is None:
            # The intermediate child's signer is cold, so this process cannot
            # authenticate any registry-only edge below it. Refuse before
            # beginning retirement of the intermediate witness; otherwise the
            # raw descendant guard can reject removal after terminal intent has
            # already made that subtree unreachable from its loaded root.
            if any(
                witness.state != "retired"
                and witness.parent_did == registry_cleanup_witness.child_did
                for witness in self._spawn_authority_registry.records()
            ):
                raise SpawnAuthorityGraphError(
                    "Registry-only child has cold descendants; load or "
                    "offboard the descendant tree before retiring its parent"
                )
        if not isinstance(child_id, str) or not child_id:
            mandate = self._child_mandates.get(child_name)
            child_id = (
                mandate.child_did
                if isinstance(mandate, SpawnMandate)
                and isinstance(mandate.child_did, str)
                and mandate.child_did
                else None
            )
        if (not isinstance(child_id, str) or not child_id) and expected_child_did:
            child_id = expected_child_did
        if expected_child_did is not None:
            try:
                if offboard_runtime:
                    await self.terminate_children(
                        expected_child_did,
                        offboard_runtime=True,
                    )
                else:
                    await self.terminate_children(expected_child_did)
            except BaseException as exc:
                if not _is_lifecycle_terminal_outcome(exc):
                    raise
                terminal_outcomes.append(exc)

        # One finite prefix spans every subsequent setup/removal/reporting
        # exit. A later independent refusal cannot replace descendant evidence.
        try:
            if (
                persistent_cleanup_child_did is not None
                and child_agent is None
                and not offboard_runtime
            ):
                # The durable child is already stopped and intentionally retained.
                # Its descendants were handled above; a repeated non-destructive
                # cascade must not enter the destructive-only cold identity seam.
                _raise_lifecycle_outcomes(
                    f"Child {child_name!r} descendant termination failed",
                    terminal_outcomes,
                )
                return True

            registration_rollback: Optional[Callable[[], Awaitable[None]]] = None
            offboarding_admission: Optional[RuntimeOffboardingAdmission] = None
            offboard_child_did: Optional[str] = None
            persistent_offboarding_key: Optional[tuple[str, str]] = None
            persistent_registration_already_removed = False
            removal_hook = None
            mandate = self._child_mandates.get(child_name)
            if mandate is None and cleanup_child_did is not None:
                mandate = self._persistent_spawn_mandates.get(
                    self._canonical_agent_name(child_name)
                )
            if mandate is None and registry_cleanup_witness is not None:
                mandate = registry_cleanup_witness.mandate
            persistent_spawn = (
                isinstance(mandate, SpawnMandate) and mandate.ttl_seconds <= 0
            )
            unregistered_persistent_rollback = (
                _unregistered_persistent_spawn_expected_agent_id is not None
            )
            if unregistered_persistent_rollback and (
                not offboard_runtime or not persistent_spawn
            ):
                raise RuntimeError(
                    "Unregistered spawn rollback requires an exact persistent child "
                    "and destructive offboarding"
                )
            if offboard_runtime and persistent_spawn and not unregistered_persistent_rollback:
                removal_hook = self._created_agent_registration_removal_hook
                offboard_child_did = expected_child_did
                if offboard_child_did is None and child_agent is not None:
                    offboard_child_did = _loaded_agent_did(child_agent)
                if not offboard_child_did:
                    offboard_child_did = mandate.child_did
                if not isinstance(offboard_child_did, str) or not offboard_child_did:
                    raise RuntimeError(
                        "Persistent spawned child identity is unavailable; "
                        "destructive offboarding was refused"
                    )
                persistent_offboarding_key = (
                    self._canonical_agent_name(child_name),
                    offboard_child_did,
                )
                persistent_registration_already_removed = (
                    persistent_offboarding_key in self._persistent_spawn_offboarding
                )
                if (
                    removal_hook is None
                    and self._startup_config_path is not None
                    and not persistent_registration_already_removed
                ):
                    raise RuntimeError(
                        "Destructive offboarding of a config-registered persistent "
                        "spawned child requires a startup-registration removal hook"
                    )

            async def compensate_registration_if_not_admitted() -> tuple[
                bool, Optional[BaseException]
            ]:
                if (
                    registration_rollback is None
                    or offboarding_admission is None
                    or offboarding_admission.started
                ):
                    return False, None
                rollback_task = asyncio.create_task(
                    registration_rollback(),
                    name=f"restore_persistent_child_registration:{child_name}",
                )
                return await await_lifecycle_task_completion(rollback_task, withdrawals=withdrawals)

            # NB: the child's own budget hold is released inside remove_agent below
            # (stop-then-release), after the cascade above has already stopped and
            # released every descendant — so refunds flow up leaf-first (#2113).

            # Shutdown the child before mutating retry bookkeeping.  A false
            # removal result or a failed/cancelled refund leaves either routing or
            # its exact delegated hold live; keeping the relationship and mandate
            # lets the ordinary terminate_child path retry safely.  ``remove_agent``
            # can also re-raise cancellation only after its owned shutdown/refund
            # tail settled.  In that terminal case reconcile the authoritative
            # state before propagating cancellation, or the removed child keeps a
            # stale mandate that consumes a spawn-cap slot forever.
            startup_registration = None
            destructive_spawn_retirement = None
            try:
                if offboard_runtime:
                    if (
                        self._startup_config_path is not None
                        and (not isinstance(child_id, str) or not child_id)
                    ):
                        raise RuntimeError(
                            "Cannot destructively terminate a child without a stable identity"
                        )
                    if isinstance(child_id, str) and child_id:
                        destructive_spawn_retirement = (
                            await self._begin_destructive_spawn_retirement(
                                child_name,
                                known_agent_id=child_id,
                            )
                        )
                        # Close durable restart authority before removing either
                        # startup-registration rail. A process death in the hook
                        # must leave a terminal witness, not an active child whose
                        # desired-state row has disappeared.
                        if (
                            removal_hook is not None
                            and not persistent_registration_already_removed
                        ):
                            assert isinstance(offboard_child_did, str)
                            assert persistent_offboarding_key is not None
                            registration_rollback = await removal_hook(
                                child_name,
                                offboard_child_did,
                            )
                            if not callable(registration_rollback):
                                raise RuntimeError(
                                    "Persistent startup registration removal did not "
                                    "provide a compensation callback"
                                )
                            self._persistent_spawn_offboarding.add(
                                persistent_offboarding_key
                            )
                            raw_registration_rollback = registration_rollback

                            async def registration_rollback() -> None:
                                await raw_registration_rollback()
                                self._persistent_spawn_offboarding.discard(
                                    persistent_offboarding_key
                                )

                            offboarding_admission = RuntimeOffboardingAdmission()
                        elif persistent_registration_already_removed:
                            # The first attempt crossed the irreversible startup-row
                            # boundary and then received a terminal cleanup outcome.
                            # Retry the exact-DID runtime deletion without asking the
                            # one-shot registration hook to remove the row again.
                            offboarding_admission = RuntimeOffboardingAdmission()
                        startup_registration = (
                            self._withdraw_committed_spawn_startup_registration(
                                child_name,
                                expected_child_did=child_id,
                            )
                        )
                    if startup_registration is not None and offboarding_admission is None:
                        offboarding_admission = RuntimeOffboardingAdmission()
            except BaseException as setup_error:
                terminal_outcomes.append(setup_error)
                if not _is_lifecycle_terminal_outcome(setup_error) and not any(is_execution_control_error(error) for error in terminal_outcomes):
                    raise
                setup_outcomes = terminal_outcomes
                settlement = asyncio.create_task(
                    self._settle_destructive_spawn_retirement(
                        destructive_spawn_retirement
                    ),
                    name=f"terminate_child_setup_retirement_settle:{child_name}",
                )
                settlement_cancelled, settlement_failure = (
                    await _collect_lifecycle_task_completion(settlement, withdrawals=withdrawals)
                )
                if settlement_failure is not None:
                    setup_outcomes.append(settlement_failure)
                rollback_cancelled, rollback_failure = (
                    await compensate_registration_if_not_admitted()
                )
                if rollback_failure is not None:
                    setup_outcomes.append(rollback_failure)
                setup_outcomes.extend(withdrawals)
                _raise_lifecycle_outcomes(
                    f"Child {child_name!r} offboarding setup failed",
                    setup_outcomes,
                )

            removed = False
            try:
                retirement_kwargs = (
                    {}
                    if destructive_spawn_retirement is None
                    else {
                        "_prestarted_spawn_retirement": destructive_spawn_retirement
                    }
                )
                removal_kwargs: dict[str, object] = {
                    "offboard_runtime": offboard_runtime,
                    **retirement_kwargs,
                }
                if offboarding_admission is not None:
                    removal_kwargs["offboarding_admission"] = offboarding_admission
                exact_cleanup_child_did = expected_child_did
                if (
                    exact_cleanup_child_did is not None
                    and child_agent is None
                    and (
                        persistent_cleanup_child_did == exact_cleanup_child_did
                        or registry_cleanup_child_did == exact_cleanup_child_did
                    )
                ):
                    # A stopped persistent child has no route to bind. Carry the
                    # exact verified registry DID and its restart config into the
                    # cold identity offboarding path instead.
                    removal_kwargs["known_agent_id"] = exact_cleanup_child_did
                    removal_kwargs["known_agent_config"] = (
                        registry_cleanup_witness.config
                        if registry_cleanup_witness is not None
                        and registry_cleanup_witness.child_did
                        == exact_cleanup_child_did
                        else self._persistent_spawn_cleanup_config(
                            child_name,
                            exact_cleanup_child_did,
                        )
                    )
                elif exact_cleanup_child_did is not None:
                    # Bind every signed or cleanup-only authority snapshot to the
                    # exact tracked child so a same-name replacement cannot be
                    # removed after any await.
                    removal_kwargs["_lifecycle_cleanup_expected_agent_id"] = (
                        exact_cleanup_child_did
                    )
                try:
                    removed = await self.remove_agent(child_name, **removal_kwargs)
                except BaseException as removal_error:
                    terminal_outcomes.append(removal_error)
                    rollback_cancelled, rollback_failure = (
                        await compensate_registration_if_not_admitted()
                    )
                    rollback_outcomes: list[BaseException] = [removal_error]
                    if rollback_failure is not None:
                        rollback_outcomes.append(rollback_failure)
                    rollback_outcomes.extend(withdrawals)
                    _raise_lifecycle_outcomes(
                        f"Child {child_name!r} removal and registration compensation failed",
                        rollback_outcomes,
                    )
                if not removed:
                    rollback_cancelled, rollback_failure = (
                        await compensate_registration_if_not_admitted()
                    )
                    if rollback_failure is not None:
                        raise execution_finite_error(rollback_failure, *withdrawals)
                    if rollback_cancelled:
                        _raise_lifecycle_outcomes("Child removal compensation observed withdrawal",
                                                  [*terminal_outcomes, *withdrawals])
            except BaseException as exc:
                terminal_outcomes.append(exc)
                if (
                    startup_registration is not None
                    and offboarding_admission is not None
                    and not offboarding_admission.started
                ):
                    self._restore_committed_spawn_startup_registration(
                        startup_registration
                    )
                if not _is_lifecycle_terminal_outcome(exc) and not any(is_execution_control_error(error) for error in terminal_outcomes):
                    raise
                retirement_settlement = asyncio.create_task(
                    self._settle_destructive_spawn_retirement(
                        destructive_spawn_retirement
                    ),
                    name=f"terminate_child_retirement_settle:{child_name}",
                )
                (
                    retirement_cancelled,
                    retirement_failure,
                ) = await _collect_lifecycle_task_completion(retirement_settlement, withdrawals=withdrawals)
                if retirement_failure is not None:
                    terminal_outcomes.append(retirement_failure)
                reconciliation = asyncio.create_task(
                    self._prune_child_tracking_if_fully_removed(parent_did, child_name),
                    name=f"terminate_child_terminal_reconcile:{child_name}",
                )
                (
                    reconciliation_cancelled,
                    reconciliation_failure,
                ) = await _collect_lifecycle_task_completion(reconciliation, withdrawals=withdrawals)
                if reconciliation_failure is not None:
                    if not _is_lifecycle_terminal_outcome(reconciliation_failure):
                        raise reconciliation_failure
                    logger.error(
                        "Unable to reconcile terminal termination of child %r",
                        child_name,
                        exc_info=(
                            type(reconciliation_failure),
                            reconciliation_failure,
                            reconciliation_failure.__traceback__,
                        ),
                    )
                    terminal_outcomes.append(
                        ChildTerminationReconciliationError(
                            child_name=child_name,
                            cause=reconciliation_failure,
                        ) if isinstance(reconciliation_failure, Exception) else reconciliation_failure
                    )
                if (
                    offboard_runtime
                    and reconciliation_failure is None
                    and reconciliation.result()
                ):
                    try:
                        self._record_destructive_child_retirement(
                            child_name,
                            child_id=child_id,
                            startup_registration=startup_registration,
                        )
                    except Exception as retirement_failure:
                        terminal_outcomes.append(retirement_failure)
                terminal_outcomes.extend(withdrawals)
                _raise_lifecycle_outcomes(
                    f"Child {child_name!r} termination had terminal failures",
                    terminal_outcomes,
                )
            if not removed:
                if (
                    startup_registration is not None
                    and offboarding_admission is not None
                    and not offboarding_admission.started
                ):
                    self._restore_committed_spawn_startup_registration(
                        startup_registration
                    )
                if terminal_outcomes:
                    terminal_outcomes.append(
                        ChildTerminationNotPerformedError(child_name=child_name)
                    )
                _raise_lifecycle_outcomes(
                    f"Child {child_name!r} descendant termination failed",
                    terminal_outcomes,
                )
                return False

            if offboard_child_did is not None:
                # The startup row was removed before destructive admission, but the
                # durable capacity/name reservation remains load-bearing until the
                # exact runtime tree is proven gone by remove_agent's completed
                # offboarding result.
                async with self._lock:
                    self._retire_persistent_spawn_registration(
                        child_name,
                        offboard_child_did,
                    )

            # ``True`` means routing has been withdrawn, not necessarily that a
            # timeout/cancellation-resistant shutdown or fenced refund is done:
            # remove_agent may have handed either to quarantine.  Keep the parent
            # edge and mandate until the authoritative maps *and* the per-name
            # reaper reservation prove the complete removal.  A terminal drain
            # performs the same reconciliation after it joins the reaper, so a
            # late failed refund that restores its hold cannot race this pruning.
            reconciliation = asyncio.create_task(
                self._prune_child_tracking_if_fully_removed(parent_did, child_name),
                name=f"terminate_child_reconcile:{child_name}",
            )
            (
                reconciliation_cancelled,
                reconciliation_failure,
            ) = await await_lifecycle_task_completion(reconciliation, withdrawals=withdrawals)
            if reconciliation_failure is not None:
                if not _is_lifecycle_terminal_outcome(reconciliation_failure):
                    raise reconciliation_failure
                logger.error(
                    "Unable to reconcile completed termination of child %r",
                    child_name,
                    exc_info=(
                        type(reconciliation_failure),
                        reconciliation_failure,
                        reconciliation_failure.__traceback__,
                    ),
                )
                terminal_outcomes.append(
                    ChildTerminationReconciliationError(
                        child_name=child_name,
                        cause=reconciliation_failure,
                    ) if isinstance(reconciliation_failure, Exception) else reconciliation_failure
                )
            if (
                offboard_runtime
                and reconciliation_failure is None
                and reconciliation.result()
            ):
                self._record_destructive_child_retirement(
                    child_name,
                    child_id=child_id,
                    startup_registration=startup_registration,
                )
            if reconciliation_failure is None and reconciliation.result():
                logger.info(
                    f"Terminated child '{child_name}' of parent '{parent_did[:30]}...'"
                )
            else:
                logger.info(
                    "Child %r routing was withdrawn, but its retry tracking remains "
                    "owned by delegated cleanup.",
                    child_name,
                )
            _raise_lifecycle_outcomes(
                f"Child {child_name!r} descendant termination failed",
                [*terminal_outcomes, *withdrawals],
            )
            return True
        except BaseException as error:
            _raise_lifecycle_outcomes(
                f"Child {child_name!r} enclosing termination failed",
                [*terminal_outcomes, error, *withdrawals],
            )

    async def terminate_children(
        self,
        parent_did: str,
        *,
        offboard_runtime: bool = False,
    ) -> int:
        """Terminate all children of a parent agent (cascading).

        Args:
            parent_did: DID of the parent whose children to terminate.
            offboard_runtime: Whether to securely delete each descendant's
                hosted runtime after shutdown. Defaults to retention.

        Returns:
            Number of children terminated.
        """
        if type(offboard_runtime) is not bool:
            raise TypeError("offboard_runtime must be a bool")
        children = list(await self.get_authoritative_children(parent_did))
        for child_name, _child_did in self._persistent_spawn_cleanup_children(
            parent_did
        ):
            if child_name not in children:
                children.append(child_name)
        lifecycle = vars(self).get("_lifecycle")
        cleanup_children = getattr(
            type(lifecycle), "cleanup_authority_children", None
        )
        if callable(cleanup_children):
            for child_name, _child_did in cleanup_children(
                lifecycle,
                parent_did=parent_did,
            ):
                if child_name not in children:
                    children.append(child_name)
        if offboard_runtime:
            for witness in self._registry_spawn_cleanup_witnesses(
                parent_did,
                excluded_child_names={
                    self._canonical_agent_name(child_name) for child_name in children
                },
            ):
                children.append(witness.child_name)
        count = 0
        terminal_outcomes: list[BaseException] = []
        for child_name in children:
            try:
                if offboard_runtime:
                    terminated = await self.terminate_child(
                        parent_did,
                        child_name,
                        offboard_runtime=True,
                    )
                else:
                    terminated = await self.terminate_child(parent_did, child_name)
                if terminated:
                    count += 1
            except BaseException as exc:
                if not _is_lifecycle_terminal_outcome(exc):
                    raise
                terminal_outcomes.append(exc)
        _raise_lifecycle_outcomes(
            f"One or more children of {parent_did!r} had terminal failures",
            terminal_outcomes,
        )
        return count

    async def shutdown_all(self) -> None:
        """Gracefully shut down every agent, then report any terminal failures.

        Fleet teardown is an ownership boundary: one agent's failed durable
        continuation must never strand a later agent's dispatcher or storage.
        Keep successful removals reflected in the relationship maps, retain
        failed agents as published, and surface all ordinary failures only once
        every candidate has received its shutdown attempt.
        """
        # A fleet shutdown and a direct terminal drain have the same ownership
        # boundary.  Own that boundary *before* attempting removal: otherwise a
        # drain can seal between this sweep's snapshot and its first DELETE,
        # making a live agent look like a false ``remove_agent(False)`` failure.
        # This also serializes concurrent fleet shutdowns, so the second owner
        # takes a fresh snapshot after the first has finished every live agent.
        withdrawals: list[BaseException] = []
        acquired = False
        discovery_error = None
        try:
            cancelled = await self._acquire_quarantined_shutdown_drain(withdrawals=withdrawals)
            acquired = True
            self._seal_agent_registration_for_shutdown_all()
            resolver = self._host_service_resolver
            if resolver is not None:
                try:
                    self.clear_host_service_resolver(resolver)
                except BaseException as error:
                    discovery_error = error
            await self._shutdown_all_while_drain_locked(cancelled=cancelled, withdrawals=withdrawals)
            if discovery_error is not None:
                raise discovery_error
        except BaseException as error:
            control = vars(self).get("_quarantined_shutdown_control")
            if discovery_error is not None and error is not discovery_error:
                raise execution_finite_error(control, error, discovery_error, *withdrawals,
                    retain_originals=True, isolate_control_originals=True)
            if control is not None or is_execution_control_error(error):
                raise execution_finite_error(
                    control, error, *withdrawals, retain_originals=True,
                    isolate_control_originals=True,
                )
            raise
        finally:
            # Armed for this one fleet shutdown; a later drain is unbudgeted
            # unless the server arms it again (#4028).
            self._shutdown_remote_work_deadline = None
            if acquired:
                self._reopen_agent_registration_after_shutdown_all()
                self._quarantined_shutdown_drain_lock.release()

    async def _shutdown_all_while_drain_locked(
        self, *, cancelled: bool, withdrawals: Optional[list[BaseException]] = None,
    ) -> None:
        """Perform one fleet sweep while owning the terminal drain boundary."""

        # Stop + release budgeted children leaf-first (#2113): reverse insertion
        # order is leaf-first (a descendant is always spawned after its ancestor),
        # so each is quiesced and its unspent hold refunded UP into its (budgeted)
        # parent before that parent is released to the root. remove_agent does the
        # stop-then-release. (A follow-up covers durable reconciliation across an
        # *ungraceful* crash.)
        # Fence first, then join each pre-fence spawn through its full create ->
        # budget -> mandate commit/rollback boundary.  Plain create/load work is
        # publication-fenced by its captured epoch and remains intentionally
        # bounded by its own initializer; waiting for arbitrary provider or
        # inception I/O here would turn a normal fleet shutdown into a hang.
        spawn_join_cancelled, spawn_failures = (
            await self._join_admitted_spawn_operations(withdrawals=withdrawals)
        )
        cancelled = spawn_join_cancelled or cancelled
        failures: list[BaseException] = list(spawn_failures)
        try:
            await drain_unpublished_llm_owners(self._unpublished_llm_owners)
        except BaseException as error:
            failures.append(error)
        candidates = list(dict.fromkeys((*self._agents, *self._child_budgets)))
        # Freeze one verified authority graph after all pre-fence spawns have
        # joined.  The display/reconciliation cache can be stale or absent;
        # shutdown ordering must follow the signed receipts that also govern
        # the descendant-removal guard.  With fewer than two candidates there
        # is no topology to order; skipping the lease also lets the terminal
        # drain promptly seal and join an already-unpublished budget release.
        verified_relations: dict[str, tuple[str, str]] = {}
        topology_read_failed = False
        if len(candidates) > 1:
            try:
                verified_relations = await self._verified_spawn_relations()
            except BaseException as exc:
                if not _is_lifecycle_terminal_outcome(exc):
                    raise
                # An unreadable authority graph cannot safely supply teardown
                # ordering, but it must not prevent unrelated agents from
                # receiving their own shutdown attempt. Retain the failure for
                # the terminal report and continue with the conservative
                # candidate/budget topology available in this process.
                topology_read_failed = True
                failures.append(exc)
                cancelled = cancelled or _contains_lifecycle_cancellation(exc)
                if withdrawals is not None:
                    withdrawals.extend(error for error in _explicit_control_chain(exc)
                                       if isinstance(error, asyncio.CancelledError)
                                       and all(error is not prior for prior in withdrawals))
                logger.warning(
                    "Unable to verify signed fleet shutdown topology; "
                    "continuing conservative teardown: %s",
                    exc,
                    exc_info=True,
                )
        removed_names: set[str] = set()
        attempted_names: set[str] = set()
        reported_budget_release_failures: set[str] = set()

        def fully_removed(name: str) -> bool:
            """Whether no routable agent, delegated hold or retained storage remains."""
            return (
                name not in self._agents
                and name not in self._child_budgets
                and not self._releases().reserves(name)
            )

        def record_failure(name: str, failure: BaseException) -> None:
            failures.append(failure)
            logger.warning("Could not completely shut down agent %r: %s", name, failure)

        async def attempt_removal(name: str, *, unpublished_hold: bool = False) -> None:
            """Attempt one removal without allowing it to abort the fleet sweep."""
            nonlocal cancelled
            attempted_names.add(name)
            failure_recorded = False
            admitted_budget_release: Optional[InflightRemovalBudgetRelease] = None
            release_ids_before_attempt = self._removal_budget_release_ids_for_child(
                name
            )
            if name not in self._agents and self._releases().deferred(name):
                # Stopped already; its release runs once its storage lets go.
                # Not a failure: the sweep reports it incomplete (#4328).
                return
            try:
                if unpublished_hold:
                    async with self._lock:
                        admitted_budget_release = self._admit_child_budget_release(name)
                    if admitted_budget_release is None:
                        return
                    release_cancelled = await self._await_child_budget_release_cancellation_safe(
                        admitted_budget_release.task
                    )
                    cancelled = cancelled or release_cancelled
                    removed = fully_removed(name)
                else:
                    # Keep the ordinary single-agent call shape unchanged.
                    # The private exception is needed only when this exact
                    # parent retains cold persistent children; passing it for
                    # every fleet member needlessly widens the interception
                    # seam used by shutdown owners and test doubles.
                    candidate = self._agents.get(name)
                    candidate_did = _loaded_agent_did(candidate)
                    if isinstance(candidate_did, str) and (
                        self._persistent_spawn_cleanup_children(candidate_did)
                        or self._registry_spawn_cleanup_witnesses(candidate_did)
                    ):
                        removed = await self.remove_agent(
                            name,
                            offboard_runtime=False,
                            _allow_stopped_persistent_descendants=True,
                        )
                    else:
                        removed = await self.remove_agent(
                            name,
                            offboard_runtime=False,
                        )
            except asyncio.CancelledError as exc:
                # The single-agent primitive completes its durable tail before
                # propagating cancellation.  Continue sweeping later agents;
                # only prune this name when the authoritative maps confirm it.
                cancelled = True
                if withdrawals is not None:
                    withdrawals.append(exc)
                removed = fully_removed(name)
                if is_execution_control_error(exc):
                    record_failure(name, exc)
                    failure_recorded = True
                elif not removed:
                    record_failure(
                        name,
                        RuntimeError("removal was interrupted before completion"),
                    )
                    failure_recorded = True
            except BaseExceptionGroup as exc:
                # A lifecycle owner can retain cancellation and an ordinary
                # cleanup failure in one group.  As with admitted spawns,
                # report that terminal evidence only after every later fleet
                # member has received its own removal attempt.
                expected, unexpected = exc.split(
                    (asyncio.CancelledError, Exception)
                )
                if unexpected is not None and not is_execution_control_error(exc):
                    raise unexpected
                assert expected is not None or is_execution_control_error(exc)
                removed = fully_removed(name)
                record_failure(name, exc if is_execution_control_error(exc) else expected)
                failure_recorded = True
                if admitted_budget_release is not None:
                    reported_budget_release_failures.add(
                        admitted_budget_release.release_id
                    )
                else:
                    reported_budget_release_failures.update(
                        self._removal_budget_release_ids_for_child(name)
                        - release_ids_before_attempt
                    )
            except Exception as exc:
                removed = fully_removed(name)
                record_failure(name, exc)
                failure_recorded = True
                if admitted_budget_release is not None:
                    # Keep its retained unsafe metadata for a later terminal
                    # drain, but this fleet shutdown already names the exact
                    # release failure above.
                    reported_budget_release_failures.add(
                        admitted_budget_release.release_id
                    )
                else:
                    # A published agent admits its release inside
                    # ``remove_agent``. Attribute only evidence created by
                    # this attempt, leaving pre-existing unsafe records for
                    # the terminal drain to report.
                    reported_budget_release_failures.update(
                        self._removal_budget_release_ids_for_child(name)
                        - release_ids_before_attempt
                    )

            # A concurrent DELETE can complete the snapshotted target while
            # this sweep is waiting on its per-DID lifecycle writer. Its later
            # ``False`` means there was nothing left for *this* caller to do,
            # not that fleet teardown failed. Only accept that result when the
            # authoritative maps prove both routing and the delegated hold are
            # gone; a live agent or retained hold remains a real failure.
            if not removed:
                removed = fully_removed(name)

            if removed:
                removed_names.add(name)
                mandate = self._child_mandates.get(name)
                if isinstance(mandate, SpawnMandate):
                    # Make the successful leaf removal visible before its
                    # parent reaches the direct-removal orphan guard, but only
                    # after every shutdown/refund/quarantine owner is gone.
                    try:
                        await self._prune_child_tracking_if_fully_removed(mandate.parent_did, name)
                    except BaseException as error:
                        if not _is_lifecycle_terminal_outcome(error):
                            raise
                        # Do not let a post-removal bookkeeping withdrawal
                        # strand independent agents or erase a prior receipt.
                        # Keep this name's relationships until reconciliation
                        # actually acknowledges their retirement.
                        removed_names.discard(name)
                        record_failure(name, error)
                        cancelled = cancelled or _contains_lifecycle_cancellation(error)
                        if withdrawals is not None:
                            withdrawals.extend(value for value in _explicit_control_chain(error)
                                               if isinstance(value, asyncio.CancelledError)
                                               and all(value is not prior for prior in withdrawals))
            elif not failure_recorded:
                record_failure(
                    name,
                    RuntimeError("remove_agent returned False; agent remains published"),
                )

        # Durable receipts, not insertion order, define the teardown topology.
        # Restored/cold agents can be published in any order, and a parent-first
        # DELETE is correctly refused while its signed child remains.  Walk the
        # retained relationship projection post-order so every descendant gets
        # its shutdown/refund attempt before its authority parent.
        candidate_by_canonical = {
            self._canonical_agent_name(name): name for name in candidates
        }
        verified_children_by_parent: dict[str, list[str]] = {}
        for _child_did, (parent_did, child_name) in verified_relations.items():
            verified_children_by_parent.setdefault(parent_did, []).append(child_name)
        # A partially committed spawn can own a delegated budget before its
        # signed relationship projection is published.  That hold still has a
        # concrete parent-wallet edge: a grandchild's parent wallet is the
        # exact DelegatedWallet owned by its budgeted parent.  Include those
        # edges in the same post-order walk so even unpublished descendants
        # refund into their parent before that parent refunds to the root.
        budget_owner_by_wallet = {
            id(delegated_wallet): child_name
            for child_name, (delegated_wallet, _parent_wallet) in (
                self._child_budgets.items()
            )
        }
        budget_children_by_parent: dict[str, list[str]] = {}
        for child_name, (_delegated_wallet, parent_wallet) in (
            self._child_budgets.items()
        ):
            parent_name = budget_owner_by_wallet.get(id(parent_wallet))
            if parent_name is not None:
                budget_children_by_parent.setdefault(parent_name, []).append(
                    child_name
                )
        visiting: set[str] = set()
        visited: set[str] = set()
        removal_order: list[str] = []

        def visit_removal_candidate(name: str) -> None:
            canonical_name = self._canonical_agent_name(name)
            if canonical_name in visited:
                return
            if canonical_name in visiting:
                # Corrupt cycles are still attempted and reported by the
                # ordinary removal guard; never recurse forever during drain.
                return
            visiting.add(canonical_name)
            child_did = self._budgeted_child_agent_id(name)
            if child_did:
                for child_name in verified_children_by_parent.get(child_did, ()):
                    candidate = candidate_by_canonical.get(
                        self._canonical_agent_name(child_name)
                    )
                    if candidate is not None:
                        visit_removal_candidate(candidate)
            for child_name in budget_children_by_parent.get(name, ()):
                candidate = candidate_by_canonical.get(
                    self._canonical_agent_name(child_name)
                )
                if candidate is not None:
                    visit_removal_candidate(candidate)
            visiting.discard(canonical_name)
            visited.add(canonical_name)
            removal_order.append(name)

        for candidate in candidates:
            visit_removal_candidate(candidate)

        for name in removal_order:
            # A partially completed spawn/boot can leave a delegated hold
            # without ever publishing its agent. It has no process to stop, but
            # its leaf-first refund remains part of the same topology.
            await attempt_removal(
                name,
                unpublished_hold=name not in self._agents,
            )

        if topology_read_failed:
            # The conservative first sweep can encounter an ancestor before a
            # child when the signed topology was unreadable. Retry the shrinking
            # live set until a pass makes no progress; each removed leaf can
            # unblock the next ancestor without trusting insertion order as
            # authority. The bound is the original candidate count, so corrupt
            # or persistently unreadable state cannot turn shutdown into a loop.
            for _ in range(len(candidates)):
                remaining = list(
                    dict.fromkeys((*self._agents, *self._child_budgets))
                )
                if not remaining:
                    break
                count_before = len(remaining)
                for name in reversed(remaining):
                    await attempt_removal(
                        name,
                        unpublished_hold=name not in self._agents,
                    )
                if len(set((*self._agents, *self._child_budgets))) >= count_before:
                    break

        # ``remove_agent`` is intentionally allowed to return once it has
        # quarantined cancellation-resistant cleanup.  Fleet/server shutdown
        # is the terminal lifecycle owner, however: do not let a following
        # server teardown close the event loop or shared storage while one of
        # those retained reapers is still releasing an owner or closing SQLite.
        try:
            cancelled = (
                await self._drain_quarantined_shutdowns_while_locked(
                    cancelled=False,
                    reported_budget_release_failures=reported_budget_release_failures,
                    withdrawals=withdrawals,
                )
            ) or cancelled
        except BaseExceptionGroup as exc:
            if is_execution_control_error(exc):
                failures.append(exc)
            drain_failures, non_failures = exc.split(Exception)
            cancellation_group: BaseExceptionGroup | None = None
            if non_failures is not None:
                cancellation_group, unexpected = non_failures.split(
                    asyncio.CancelledError
                )
                if unexpected is not None and not is_execution_control_error(exc):
                    raise unexpected
            cancelled = cancelled or cancellation_group is not None
            if drain_failures is not None and not is_execution_control_error(exc):
                failures.append(drain_failures)
            logger.warning(
                "Quarantined agent shutdown cleanup retained cancellation or "
                "failure outcomes",
                exc_info=True,
            )
        except asyncio.CancelledError as exc:
            cancelled = True
            if is_execution_control_error(exc):
                failures.append(exc)
        except Exception as exc:
            failures.append(exc)
            logger.warning(
                "Quarantined agent shutdown cleanup did not complete safely: %s",
                exc,
                exc_info=True,
            )

        # A release deferred to a reaper's storage handle runs once that
        # reaper has closed its storage, which the drain above has joined.
        # Join the ones that can now run; one whose storage is still retiring
        # stays deferred and the sweep reports it incomplete (#4328).
        failures.extend(await self._releases().join_ready_releases())

        # A bounded DELETE may initially look fully removed after handing a
        # fenced refund to quarantine.  The terminal drain above can then
        # observe that refund fail and restore its exact hold.  Re-evaluate the
        # authoritative routing/hold state before pruning relationships: a
        # restored hold needs its mandate and parent edge for normal retry.
        removed_names = {
            name for name in removed_names if fully_removed(name)
        }

        # Only successful removals may disappear from relationship state. A
        # failed child stays visible to its parent and retains its mandate for a
        # future recovery/termination attempt.
        for child_name in removed_names:
            self._child_mandates.pop(child_name, None)
        for parent_did, children in list(self._parent_children.items()):
            remaining_children = [
                child_name for child_name in children if child_name not in removed_names
            ]
            if remaining_children:
                self._parent_children[parent_did] = remaining_children
            else:
                self._parent_children.pop(parent_did, None)

        remaining_agents = list(self._agents)
        remaining_holds = list(self._child_budgets)
        not_yet_released = self._releases().deferred_names()
        if remaining_agents or remaining_holds or not_yet_released:
            logger.warning(
                "Fleet shutdown incomplete; agents still published=%s, "
                "delegated holds still active=%s, stopped agents whose "
                "resources are not yet released (their storage is still "
                "retiring)=%s",
                remaining_agents,
                remaining_holds,
                not_yet_released,
            )
        else:
            logger.info("All agents shut down")

        terminal = execution_finite_error(*failures, *(withdrawals or ()))
        if terminal is not None and is_execution_control_error(terminal):
            # Aggregate only after the complete fleet sweep, but preserve the
            # original receipts without making one their metadata destination.
            raise terminal
        if cancelled and failures:
            raise BaseExceptionGroup(
                "Fleet shutdown observed cancellation and agent failures",
                [asyncio.CancelledError(), *failures],
            )
        if cancelled:
            raise asyncio.CancelledError()
        if failures:
            raise BaseExceptionGroup(
                "One or more fleet agents failed to shut down", failures
            )
