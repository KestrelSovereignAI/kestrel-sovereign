"""
Scheduler Feature -- cron-based scheduled task execution for agents.

Allows agents to create, manage, and monitor scheduled tasks that run on
cron expressions. Tasks are persisted in the database and survive restarts.
A background asyncio runner checks for due tasks every 30 seconds.

Valid scheduled task names are validated at creation time (#1618):
``schedule_add`` rejects any name that is neither a built-in cron source
nor a discoverable feature tool, so a typo / unregistered name (e.g.
``github_pr_watch`` before it was registered) fails loudly instead of
silently failing every tick with "Unknown task".

Built-in cron sources (see ``signals/sources/scheduler.py`` CRON_TASKS):
    backup_snapshot       -- snapshot the agent's data via the sync service
    trash_retention       -- hard-purge soft-deleted conversation rows
                             past their per-agent retention window (#764),
                             and age out operational telemetry (health_log,
                             task_execution_log, signal_log,
                             restart_status_events) (#3785)
    training_cycle        -- run a LoRA training cycle (ReflectionFeature)
    morning_signal        -- produce the daily briefing artifact
    strategy_reconcile_blockers -- resolve strategy-ledger blockers whose
                             GitHub issue closed; seeded daily before
                             morning_signal with apply=yes (#3537)
    sleep                 -- THE nightly memory-maintenance cycle (#1674 P3):
                             reflection (via the subscribed sleep hook) +
                             consolidation + the forgetting deletion tier, all
                             through MemorySystem.consolidate(). Activity-gated;
                             skip_export=True (backups own DR). Supersedes the
                             auto-seeded memory_consolidate + reflect crons.
    reflect               -- reflection workflow tool (ReflectionFeature). Still
                             schedulable, but no longer auto-seeded — reflection
                             subscribes to `sleep` via sleep_hooks.
    memory_consolidate    -- consolidate short-term memory into episodes + run
                             the [forgetting] deletion tier. Still schedulable,
                             but no longer auto-seeded — `sleep` runs the same
                             MemorySystem.consolidate() flow nightly (#1674).
    wait_reconcile        -- poll every MonitorableWaitable provider's
                             in-flight handles, wake on any terminal
                             transition (Wave 2 of #1860)
    restart_coordinator   -- execute pending restart requests (#1512)
    github_pr_watch       -- poll a GitHub PR/issue, wake on relevant
                             state/comment/check/merge changes (#1618)
    ecosystem_discovery_watch -- run stale-work/red-CI discovery and wake
                             only on actionable new/changed/resolved findings
                             (#2281)
    bootstrap_timeout_check -- flag agents left bootstrap_state=pending
                              past the timeout (#378)

Any loaded feature tool can also be scheduled by its tool name.

Tools:
    !schedule list                          -- list all scheduled tasks
    !schedule add <cron> <task> [args_json] -- add a new task
    !schedule remove <task_id>             -- remove a task
    !schedule pause <task_id>              -- pause a task
    !schedule resume <task_id>             -- resume a paused task
    !schedule history                      -- recent execution history
"""

import json
from kestrel_sovereign.hooks.decision_gate import host_approval_scope
from kestrel_sovereign.execution_custody import is_execution_control_error
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from collections.abc import Mapping
from typing import Any, Callable, Dict, Optional

from kestrel_sdk.tools.base import ToolCategory
from kestrel_sdk.tools.result import ToolResult, ToolResultStatus
from kestrel_sovereign.agent.sleep import SLEEP_FAILURE_REASONS
from kestrel_sovereign.features.scheduler.constants import (
    MISSED_COGNITION_STATUS,
)
from kestrel_sovereign.features.scheduler.outcome import (
    PAUSE_CAUSE_COLUMNS,
    PAUSE_CAUSE_PROJECTION,
    PAUSE_CAUSE_PROJECTION_WIDTH,
    PauseCause,
    ScheduledTaskOutcome,
    redact_stored_result_text,
)
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.features.scheduler.cron import (
    CronParseError,
    get_timezone,
    next_run,
    parse,
)
from kestrel_sovereign.features.scheduler.failure_streak import (
    FAILURE_STREAK_PROJECTION,
    FAILURE_STREAK_PROJECTION_WIDTH,
    failure_streak_view,
)
from kestrel_sovereign.features.scheduler.runner import (
    ROLLOUT_AMBIGUOUS_LEGACY_OCCURRENCE,
    SCHEDULER_PROTOCOL_VERSION,
    SCHEDULER_ROLLOUT_STATE_QUIESCING,
    ScheduledTaskOwnerUnavailable,
    SchedulerDispatchNotReady,
    SchedulerProtocolVersionIncompatible,
    SchedulerRunner,
    adopt_scheduler_registration_ownership,
    scheduler_database_clock,
    scheduler_database_now_sql,
    validate_schedule_idempotency_base,
)
from kestrel_sovereign.features.scheduler.status import (
    LEGACY_SCHEDULER_PAUSE_PROJECTION,
)
from kestrel_sovereign.features.storage_access import resolve_feature_database
from kestrel_sovereign.signals.sources.self_followup import (
    TASK_NAME as SELF_FOLLOWUP_TASK_NAME,
)
from kestrel_sovereign.storage.sync.targets import SYNC_TARGET_KINDS

logger = logging.getLogger(__name__)

# Built-in cron tasks that were seeded by a prior version but no longer have a
# handler/source. Their persisted scheduled_tasks rows are deleted once on
# startup so they don't fire forever as "Unknown task". Add a name here when a
# built-in cron is retired; never list user-schedulable feature tools.
_RETIRED_BUILTIN_CRON_TASKS = frozenset({
    "cognition_retention",  # #1674 — superseded by [forgetting] in memory_consolidate
    "talon_monitor",  # #1860 Wave 2 — superseded by the generic wait_reconcile
})

# Tools whose contract requires endpoint-owned caller authority cannot be
# executed by an unattended scheduler tick. Their separate background
# coordinators remain valid built-in cron sources; only the authority-bearing
# request surface is excluded here.
_AUTHORITY_BOUND_TASKS = frozenset(
    {
        "request_restart",
        "acknowledge_restart_escalation",
        "grant_restart_delegation",
        "revoke_restart_delegation",
    }
)

# Stable namespace used to distinguish core-owned schedule rows from user rows.
_BUILTIN_SCHEDULE_IDEMPOTENCY_PREFIX = "scheduler:builtin:v1:"

# Obsolete core registrations whose task names remain valid user-schedulable
# tools. Match their durable built-in identity, never their cron/args: a user is
# allowed to choose the exact same cadence and payload. Mapped task name -> the
# idempotency key persisted by ``_ensure_builtin_schedule``.
_SUPERSEDED_BUILTIN_SCHEDULE_KEYS = {
    "signal_dispatch": (
        f"{_BUILTIN_SCHEDULE_IDEMPOTENCY_PREFIX}signal_dispatch"
    ),
}

# The existing legacy migration for memory-maintenance seeds remains
# signature-based and scoped to those two names. Mapped name -> (cron, args).
_SUPERSEDED_AUTOSEEDS = {
    "memory_consolidate": ("0 4 * * *", {}),
    "reflect": ("0 */4 * * *", {"scope": "all", "depth": "normal"}),
}


#: One code per shipped target kind, from ``SYNC_TARGET_KINDS``.
_BACKUP_TARGET_FAILED_BY_KIND: dict[str, str] = {
    kind: f"BACKUP_TARGET_FAILED_{kind.upper()}" for kind in SYNC_TARGET_KINDS
}


def backup_target_failure_code(kind: object) -> str:
    """The ``backup_snapshot`` reason code naming a failed target of ``kind``.

    ``kind`` is a ``SyncTarget.kind`` token. Only a kind in the census has a
    code of its own; any other kind (empty, unknown to the census, or not a
    string at all) yields the kind-less code, which is declared, so a
    third-party target still reports as a failed target rather than being
    dropped at the membership door into the bare failure this ticket removes.
    """
    key = kind.strip().lower() if isinstance(kind, str) else ""
    return _BACKUP_TARGET_FAILED_BY_KIND.get(key, "BACKUP_TARGET_FAILED")


#: The closed vocabulary ``_handle_backup_snapshot`` may return. Every failed
#: pass is one of: every attempted target failed (there is no current
#: snapshot), more than one but not every attempted target failed (a snapshot
#: exists somewhere), or exactly one failed, named by its kind when the census
#: knows it. A destination a policy denied, or the unchanged-DB placeholder,
#: was not attempted (``SyncResult.attempted``) and counts on neither side.
BACKUP_SNAPSHOT_REASON_CODES: frozenset[str] = frozenset(
    {"BACKUP_ALL_TARGETS_FAILED", "BACKUP_TARGETS_FAILED", "BACKUP_TARGET_FAILED"}
) | frozenset(_BACKUP_TARGET_FAILED_BY_KIND.values())


class SchedulerFeature(Feature):
    """
    Cron/scheduler system for running agent tasks on a schedule.

    On initialize(), creates DB tables and prepares a background runner.
    Standalone polling is armed only from ``on_agent_ready``; a shared
    PostgreSQL host owns one fleet runner instead.
    """

    #: The reason codes this feature's own built-in tasks may return in a
    #: failed ScheduledTaskOutcome: the sleep cycle's closed vocabulary plus
    #: SLEEP_FAILED, the raised-cycle code ``_handle_sleep`` sets itself. The
    #: signal boundary admits a code by membership here (see
    #: ``Feature.tool_reason_codes``), so the vocabulary lives with its owner,
    #: not in the core signals module.
    tool_reason_codes = {
        "sleep": frozenset({"SLEEP_FAILED"}) | SLEEP_FAILURE_REASONS,
        "backup_snapshot": BACKUP_SNAPSHOT_REASON_CODES,
    }

    @property
    def tool_description(self) -> str:
        return (
            "Manage scheduled tasks - add, remove, pause, resume cron-based "
            "tasks for memory consolidation, wellness checks, audit anchoring, "
            "and custom operations"
        )

    @staticmethod
    def _scheduler_mutation_wrote(result: Any) -> bool:
        """Interpret real rowcounts while keeping lightweight DB doubles usable."""

        if isinstance(result, bool):
            return result
        if isinstance(result, int):
            return result > 0
        return True

    def _pending_scheduler_registration_nonce(self) -> Optional[str]:
        """Return this dynamic onboarding's private schedule ownership marker.

        The manager keeps the registration object on an agent until host
        onboarding commits.  Scheduler rows written in that window can be
        removed by its rollback; any row without this registration's nonce is
        never inferred to belong to the failed registration.
        """

        registration = getattr(
            self.agent, "_dynamic_scheduler_tenant_registration", None
        )
        nonce = getattr(registration, "registration_nonce", None)
        return nonce if isinstance(nonce, str) and nonce else None

    @staticmethod
    def _rollout_mutation_error() -> ToolResult:
        """Return the fail-closed response for an unacknowledged rollout."""

        return ToolResult.failed(
            "Scheduler protocol rollout is not active for this agent. "
            "Do not create, resume, or change schedules until legacy "
            "scheduler replicas are drained and the rollout nonce is acknowledged."
        )

    async def initialize(self):
        """Initialize the scheduler: set up DB refs, register cron sources
        with the SignalDispatcher (Phase 4 of #889), and prepare polling."""
        self._db = None
        self._agent_id = ""
        self._runner: Optional[SchedulerRunner] = None
        self._initialized_monotonic = time.monotonic()
        self._polling_managed_by_host = (
            getattr(self.agent, "_scheduler_polling_managed_by_host", False)
            is True
        )
        # Watch keys with a wake accepted onto the queue whose terminal
        # delivery has not settled yet (#2532). A watcher checkpoint only
        # advances once its wake lands, so until then the baseline still holds
        # the PRIOR fingerprint and every tick re-detects the same change.
        # Without this guard that would enqueue a duplicate wake per tick for
        # the whole length of a cognition turn — the #2738 storm shape.
        self._inflight_watch_deliveries: set = set()

        self._db = resolve_feature_database(self.agent)

        # Agent identity (DID is the canonical source of truth)
        self._agent_id = self.agent.did

        if self._db is None:
            logger.warning("SchedulerFeature: no database available, running in no-op mode")
            return

        # Register one source per built-in cron task with the dispatcher.
        # Done at initialize() (not post_all_features_loaded) so the
        # registry is stable before the background runner starts polling.
        # Tools that depend on other features (e.g. `reflect` requires
        # ReflectionFeature) register their sources unconditionally; if
        # the underlying tool isn't loaded the handler raises and the
        # dispatcher captures it as FAILED. Saner than dynamic registration.
        from kestrel_sovereign.signals.sources.scheduler import (
            build_cron_registrations,
        )

        registry = getattr(self.agent, "signal_registry", None)
        if registry is not None:
            cron_registrations = build_cron_registrations(
                tool_lookup=self._lookup_raw_tool_result,
                reason_codes_lookup=self._declared_reason_codes,
                builtin_handlers=self._builtin_cron_handlers(),
                agent=self.agent,
            )
            from kestrel_sovereign.signals import RegistrationPolicy

            # OPTIONAL policy (#2522): a feature reload re-registering an
            # equivalent cron source is a no-op; a name clash with a DIFFERENT
            # contract is reported (logged loudly) rather than silently skipped
            # by the old ``name not in registry`` precheck. Never raises, so
            # scheduler init is not aborted by one bad source.
            # Registered AS THIS FEATURE, so shutdown / boot rollback releases
            # exactly these (#2522 P2) and the registry never has to infer who
            # the holder is (#3074).
            self._register_signal_sources(
                cron_registrations, RegistrationPolicy.OPTIONAL
            )

            # github_pr_watch (#1618) is an ACTION cron task that, on a
            # relevant change, enqueues a COGNITION github.pr_activity
            # signal. Register that downstream source here so the wake
            # has a prompt template and policy. The watcher is built-in
            # (no GitHub feature required), so the source lives with the
            # scheduler rather than an external package.
            from kestrel_sovereign.signals.sources.github_pr_watch import (
                build_github_pr_activity_registration,
            )

            self._register_signal_sources(
                build_github_pr_activity_registration(),
                RegistrationPolicy.OPTIONAL,
            )

            from kestrel_sovereign.signals.sources.ecosystem_discovery import (
                build_ecosystem_discovery_registration,
            )

            self._register_signal_sources(
                build_ecosystem_discovery_registration(),
                RegistrationPolicy.OPTIONAL,
            )
        else:
            logger.warning(
                "SchedulerFeature: no signal_registry on agent, "
                "cron tasks will not be dispatched as signals"
            )

        # A shared-PostgreSQL AgentManager host owns one fleet runner with
        # live authority and lifecycle locks. A second agent-scoped runner
        # would keep executing from its frozen DID after administrative
        # removal, so hosted agents deliberately expose no polling runner.
        if self._polling_managed_by_host:
            logger.info(
                "SchedulerFeature prepared for host-owned polling (%s)",
                self._agent_id,
            )
            return

        # Prepare the durable protocol and tables now so post-load can seed
        # defaults, but do not poll until on_agent_ready. Other features still
        # have post-load wiring to complete, and an overdue one-shot must not be
        # terminalized while its built-in owner is transiently unavailable.
        self._runner = SchedulerRunner(
            db=self._db,
            agent_id=self._agent_id,
            executor=self._dispatch_scheduled_task,
            misfire_grace_seconds=self._load_misfire_grace_seconds(),
            max_concurrent_tasks=self._load_max_concurrent_tasks(),
            lease_seconds=self._load_lease_seconds(),
            runtime_task_factory=(
                self.agent._track_runtime_task
                if callable(getattr(type(self.agent), "_track_runtime_task", None))
                else None
            ),
            occurrence_task_factory=(
                self.agent._track_background_task
                if callable(getattr(type(self.agent), "_track_background_task", None))
                else None
            ),
            failure_alert_threshold=self._load_failure_alert_threshold(),
        )
        await self._runner.start(polling=False)
        logger.info("SchedulerFeature initialized; polling awaits agent readiness")

    def _builtin_cron_handlers(self) -> Dict[str, Any]:
        """Built-in cron tasks this feature executes itself, without a tool.

        Every other ``CRON_TASKS`` entry delegates to a tool some feature
        registers; see :meth:`_require_scheduled_tool_owner`.
        """
        return {
            "backup_snapshot": self._handle_backup_snapshot,
            "trash_retention": self._run_trash_retention,
            "github_pr_watch": self._run_github_pr_watch,
            "ecosystem_discovery_watch": self._run_ecosystem_discovery_watch,
            "sleep": self._handle_sleep,
            "wait_reconcile": self._run_wait_reconcile,
            "bootstrap_timeout_check": self._run_bootstrap_timeout_check,
        }

    async def on_agent_ready(self, agent) -> None:
        """Arm standalone polling only after every feature finished post-load."""

        if self._runner is not None:
            await self._runner.arm()

    @staticmethod
    def _load_max_concurrent_tasks() -> int:
        """Read ``[scheduler] max_concurrent_tasks`` from kestrel.toml.

        Defaults to ``DEFAULT_MAX_CONCURRENT_TASKS`` (#1675). Operators set 1
        to run occurrences strictly serially; polling continues either way
        (#3465)."""
        from kestrel_sovereign.config import load_section
        from kestrel_sovereign.features.scheduler.runner import (
            DEFAULT_MAX_CONCURRENT_TASKS,
        )

        cfg = load_section("scheduler") or {}
        raw = cfg.get("max_concurrent_tasks", DEFAULT_MAX_CONCURRENT_TASKS)
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            logger.warning(
                "Invalid scheduler.max_concurrent_tasks=%r, using %d",
                raw, DEFAULT_MAX_CONCURRENT_TASKS,
            )
            return DEFAULT_MAX_CONCURRENT_TASKS

    @staticmethod
    def _load_misfire_grace_seconds() -> int:
        """Read ``[scheduler] misfire_grace_seconds`` from kestrel.toml.

        Defaults to ``DEFAULT_MISFIRE_GRACE_SECONDS`` (host-suspend
        resilience, #1545). Operators set 0 to disable the rail and restore
        legacy fire-every-overdue-task behaviour."""
        from kestrel_sovereign.config import load_section
        from kestrel_sovereign.features.scheduler.runner import (
            DEFAULT_MISFIRE_GRACE_SECONDS,
        )

        cfg = load_section("scheduler") or {}
        raw = cfg.get("misfire_grace_seconds", DEFAULT_MISFIRE_GRACE_SECONDS)
        try:
            return max(0, int(raw))
        except (TypeError, ValueError):
            logger.warning(
                "Invalid scheduler.misfire_grace_seconds=%r, using %ds",
                raw, DEFAULT_MISFIRE_GRACE_SECONDS,
            )
            return DEFAULT_MISFIRE_GRACE_SECONDS

    @staticmethod
    def _load_lease_seconds() -> int:
        """Read the durable claim lease interval from ``[scheduler]``.

        A lease is renewed while dispatch is active.  It is deliberately much
        longer than normal polling jitter, but finite so a dead replica's work
        can be recovered by another runner.
        """
        from kestrel_sovereign.config import load_section
        from kestrel_sovereign.features.scheduler.runner import DEFAULT_LEASE_SECONDS

        cfg = load_section("scheduler") or {}
        raw = cfg.get("lease_seconds", DEFAULT_LEASE_SECONDS)
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            logger.warning(
                "Invalid scheduler.lease_seconds=%r, using %ds",
                raw, DEFAULT_LEASE_SECONDS,
            )
            return DEFAULT_LEASE_SECONDS

    @staticmethod
    def _load_failure_alert_threshold() -> int:
        """Read ``[scheduler] failure_alert_threshold`` from kestrel.toml.

        How many consecutive failures of one schedule record its failure
        marker (#3280). Defaults to ``DEFAULT_FAILURE_ALERT_THRESHOLD``; the
        marker is visibility only and changes no execution decision.
        """
        from kestrel_sovereign.config import load_section
        from kestrel_sovereign.features.scheduler.failure_streak import (
            DEFAULT_FAILURE_ALERT_THRESHOLD,
        )

        cfg = load_section("scheduler") or {}
        raw = cfg.get("failure_alert_threshold", DEFAULT_FAILURE_ALERT_THRESHOLD)
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            logger.warning(
                "Invalid scheduler.failure_alert_threshold=%r, using %d",
                raw, DEFAULT_FAILURE_ALERT_THRESHOLD,
            )
            return DEFAULT_FAILURE_ALERT_THRESHOLD

    @staticmethod
    def _legacy_ecosystem_discovery_watch(task: Dict[str, Any]) -> bool:
        """Whether a persisted watch depended on the removed provider default.

        Current watches name a concrete feature-owned discovery tool. The
        pre-extraction schema omitted that field and implicitly selected a
        bundled provider. Empty/whitespace values are equally non-actionable.
        """

        if task.get("task_name") != "ecosystem_discovery_watch":
            return False
        args = task.get("args")
        if not isinstance(args, dict):
            return True
        return not str(args.get("tool") or "").strip()

    async def post_all_features_loaded(self, agent):
        """Register default scheduled tasks after all features are loaded.

        Idempotent — checks for existing tasks before adding.
        Only schedules reflection/training if ReflectionFeature is available.
        """
        # Register the ``ci:`` Waitable provider so a GitHub PR merge/check
        # wait can be durably watched/re-armed across restart (#2729). Done
        # before the no-DB early return: the CI provider polls GitHub over the
        # network (via GITHUB_TOKEN) and does not need the scheduler DB, and
        # registering the kind also makes it available for wait-registration
        # ownership cross-checks.
        registry = getattr(agent, "wait_registry", None)
        if registry is not None:
            from kestrel_sovereign.features.scheduler.ci_wait_provider import (
                CIWaitable,
            )

            # Record ownership so base shutdown()/boot rollback unregisters it.
            self._register_wait_provider(registry, CIWaitable(self), replace=True)

        from kestrel_sovereign.agent.runtime_start import maintenance_boot_active

        if maintenance_boot_active(agent) or not self._db:
            return

        # Check what's already scheduled
        existing = await self.schedule_list()
        existing_tasks = (existing.data or {}).get("tasks", []) if existing.data else []
        existing_names = {t["task_name"] for t in existing_tasks}

        # Older releases allowed endpoint-authorized mutation tools to be
        # persisted as unattended cron rows.  Refusing new rows is not enough:
        # an upgraded host would otherwise keep retrying the already-durable
        # back door forever.  Remove every such row, including paused ones;
        # the coordinator cron remains the only schedulable half of restart.
        authority_bound = _AUTHORITY_BOUND_TASKS & existing_names
        for task in existing_tasks:
            if task["task_name"] in authority_bound:
                task_id = task["id"]
                removal = await self.schedule_remove(task_id)
                if removal.status is not ToolResultStatus.OK:
                    # A peer replica may have listed and removed the same
                    # unsafe legacy row between our snapshot and delete.  That
                    # is the desired terminal state, not a boot failure.  Only
                    # accept it after a fresh authoritative list proves this
                    # exact tenant-owned row is already absent; storage/list
                    # failures and rows that remain visible still fail closed.
                    refreshed = await self.schedule_list()
                    refreshed_data = (
                        refreshed.data if isinstance(refreshed.data, dict) else None
                    )
                    refreshed_tasks = (
                        refreshed_data.get("tasks")
                        if refreshed_data is not None
                        else None
                    )
                    already_absent = (
                        refreshed.status is ToolResultStatus.OK
                        and isinstance(refreshed_tasks, list)
                        and not any(
                            current.get("id") == task_id
                            for current in refreshed_tasks
                            if isinstance(current, dict)
                        )
                    )
                    if already_absent:
                        logger.warning(
                            "Authority-bound schedule '%s' (id=%s) was "
                            "removed concurrently by another scheduler replica",
                            task["task_name"],
                            str(task_id)[:8],
                        )
                        continue
                    raise RuntimeError(
                        "Failed to remove authority-bound schedule "
                        f"'{task['task_name']}' (id={task_id}): "
                        f"{removal.error or 'unknown scheduler error'}"
                    )
                logger.warning(
                    "Removed authority-bound schedule '%s' (id=%s): this "
                    "request surface requires a live sovereign caller",
                    task["task_name"],
                    str(task_id)[:8],
                )
        existing_names -= authority_bound

        # One-time cutover cleanup: drop persisted schedule rows for built-in
        # cron tasks that no longer exist. An agent that booted on a prior
        # version had `cognition_retention` (#1715) seeded into scheduled_tasks;
        # after #1674 removed its handler+source, that orphan row would fire
        # every tick with no CRON registration and fail tool lookup as an
        # "Unknown task". Delete such rows so the cutover is clean rather than
        # noisy. (Built-in only — user-scheduled feature tools are never touched.)
        retired = _RETIRED_BUILTIN_CRON_TASKS & existing_names
        for task in existing_tasks:
            if task["task_name"] in retired:
                # schedule_list() exposes the row identifier as "id".
                task_id = task["id"]
                await self.schedule_remove(task_id)
                logger.info(
                    "Removed retired built-in schedule '%s' (id=%s)",
                    task["task_name"], str(task_id)[:8],
                )
        existing_names -= retired

        # Provider-ownership cutover for ecosystem discovery (#2281 / Talon
        # extraction). Older rows relied on core's implicit
        # ``scan_stale_work`` default and therefore carry no ``args.tool``.
        # Core can no longer choose a concrete feature provider on their
        # behalf. Pause only those legacy rows; explicitly configured watches
        # remain untouched. Keeping the row (rather than deleting it) preserves
        # its cadence/filter arguments so an operator can recreate it with an
        # enabled feature-owned discovery tool after reading the diagnostic.
        for task in existing_tasks:
            if not self._legacy_ecosystem_discovery_watch(task):
                continue
            # ``schedule_list`` exposes the durable enabled bit. A prior boot
            # may already have completed this cutover; do not re-run the pause
            # transaction or repeat its warning on every subsequent boot.
            if task.get("enabled") is False:
                continue
            task_id = task["id"]
            paused = await self.schedule_pause(task_id)
            if paused.status is ToolResultStatus.OK:
                logger.warning(
                    "Paused legacy ecosystem_discovery_watch schedule id=%s: "
                    "core no longer supplies an implicit discovery tool. "
                    "Recreate this watch with the same cron/filter arguments "
                    "and args_json containing an explicit enabled "
                    "feature-owned tool (for example "
                    "{\"tool\":\"<discovery-tool>\",\"tool_args\":{...}}), "
                    "then remove the paused legacy row.",
                    str(task_id),
                )
            else:
                logger.error(
                    "Legacy ecosystem_discovery_watch schedule id=%s lacks "
                    "required args.tool and could not be paused: %s. Remove "
                    "or pause it manually, then recreate it with an explicit "
                    "feature-owned discovery tool.",
                    str(task_id),
                    paused.error or "unknown scheduler error",
                )

        # Remove the former signal_dispatch auto-seed by its exact durable core
        # identity. Cron and args are deliberately irrelevant: users may create
        # their own signal_dispatch row at 08:05 with {} and it must survive.
        # Once the identified row is removed it is absent from later snapshots,
        # making this naturally one-time without a second migration marker.
        for task in existing_tasks:
            expected_key = _SUPERSEDED_BUILTIN_SCHEDULE_KEYS.get(
                task["task_name"]
            )
            if expected_key is None:
                continue
            if task.get("idempotency_key") != expected_key:
                continue
            await self.schedule_remove(task["id"])
            existing_names.discard(task["task_name"])
            logger.info(
                "Removed obsolete core schedule '%s' (id=%s, key=%s)",
                task["task_name"],
                str(task["id"])[:8],
                expected_key,
            )

        # Cutover for legacy memory-maintenance auto-seeds whose task names are
        # still valid tools. Never blanket-retire these names: remove only rows
        # matching their former core signature, leaving customized schedules
        # intact so the old defaults cannot duplicate nightly sleep.
        for task in existing_tasks:
            seed = _SUPERSEDED_AUTOSEEDS.get(task["task_name"])
            if seed is None:
                continue
            cron, args = seed
            if task.get("cron_expression") == cron and task.get("args") == args:
                await self.schedule_remove(task["id"])
                existing_names.discard(task["task_name"])
                logger.info(
                    "Removed obsolete core auto-seed '%s' (id=%s)",
                    task["task_name"], str(task["id"])[:8],
                )

        # Reflection-dependent schedules only if ReflectionFeature is loaded
        has_reflection = "ReflectionFeature" in agent.features

        from kestrel_sovereign.storage.retention import (
            DEFAULT_RETENTION_CRON,
        )

        defaults = [
            ("backup_snapshot", "0 */4 * * *", "{}"),
            ("morning_signal", "0 8 * * *", "{}"),
            # Trash retention sweep (#764). Hard-purges soft-deleted
            # conversation rows past the per-agent retention window.
            # Operators tune frequency via `!schedule` and the window
            # via [trash] in kestrel.toml.
            ("trash_retention", DEFAULT_RETENTION_CRON, "{}"),
        ]

        # Nightly sleep cycle (#1674 P3) — the ONE built-in memory-maintenance
        # cron. sleep() runs reflection (via the subscribed sleep hook),
        # consolidation, and the forgetting deletion tier through the single
        # MemorySystem.consolidate() chokepoint. skip_export=True: backups stay
        # on their own 4h disaster-recovery cadence (backup_snapshot), so sleep
        # doesn't double-snapshot. Replaces the old memory_consolidate + reflect
        # crons (retired below) so we don't have several crons each touching
        # memory. Seeded when MemoryFeature is present (there's memory to tend).
        if "MemoryFeature" in agent.features:
            defaults.append(
                ('sleep', "0 4 * * *", '{"skip_export": true}'),  # nightly at 4am
            )

        if has_reflection:
            # Reflection no longer has its own cron — it subscribes to the sleep
            # cycle via agent.sleep_hooks (on_pre_sleep / on_post_
            # consolidation). LoRA training stays a separate nightly job (it's
            # model training, not memory maintenance).
            defaults.append(
                ("training_cycle", "0 3 * * *", '{"iterations":3,"depth":"normal"}'),
            )

        # Generic wait reconciler (Wave 2 of #1860) — the core, always-on
        # monitor for all provider-owned waits. Cheap (no LLM, just polling
        # each MonitorableWaitable provider's in-flight
        # handles) so 1/min cadence is fine. Emits one COGNITION signal
        # per terminal-state transition (provider-specific source when the
        # provider declares one, else wait.complete). Unconditional — the
        # reconciler is core and no-ops cleanly when no monitorable
        # provider is registered.
        defaults.append(("wait_reconcile", "* * * * *", "{}"))

        # Restart coordinator (#1512) — installs only if the
        # RestartCoordinatorFeature is loaded. Cheap (no LLM; idle
        # unless a request is pending) so 1/min is fine. Emits one
        # restart.completed signal per row after the agent boots
        # back up post-restart.
        if "RestartCoordinatorFeature" in agent.features:
            defaults.append(("restart_coordinator", "* * * * *", "{}"))

        # Blocker reconciliation (#3537) — daily at 07:30, before the 08:00
        # morning_signal, so the briefing lists blockers whose issues are
        # still open and reports the rows the run could not check. Applies:
        # a report-only run resolves nothing, and nothing else ever did.
        if "StrategicMemoryFeature" in agent.features:
            defaults.append(
                ("strategy_reconcile_blockers", "30 7 * * *", '{"apply": "yes"}')
            )

        for task_name, cron, args in defaults:
            # ``schedule_list`` is a snapshot used only for migration cleanup
            # above.  Every default must still take the transactional path:
            # a concurrent host can rely on a pending registration's already
            # listed row, which atomically adopts that exact row before
            # returning it.
            result = await self._ensure_builtin_schedule(
                cron_expression=cron,
                task_name=task_name,
                args_json=args,
            )
            if result.status is ToolResultStatus.OK:
                if (result.data or {}).get("existing"):
                    logger.debug(
                        "Schedule '%s' already exists after durable recheck",
                        task_name,
                    )
                else:
                    logger.info(
                        "Scheduled '%s' (%s), next: %s",
                        task_name,
                        cron,
                        (result.data or {}).get("next_run_at"),
                    )
            else:
                logger.warning("Failed to schedule '%s': %s", task_name, result.error)

    async def _ensure_builtin_schedule(
        self,
        *,
        cron_expression: str,
        task_name: str,
        args_json: str,
    ) -> ToolResult:
        """Ensure one core default under the durable rollout serialization.

        ``post_all_features_loaded`` can run concurrently on two replicas.
        Its outer list is only an optimization; this in-transaction logical
        recheck is the authority. The deterministic base identifies core's
        auto-seed without imposing a global uniqueness rule on ``task_name``:
        users may still create any number of independently keyed schedules.
        """

        if not self._db:
            return ToolResult.failed("Database not available")
        stable_idempotency = (
            f"{_BUILTIN_SCHEDULE_IDEMPOTENCY_PREFIX}{task_name}"
        )
        try:
            async with self._schedule_transaction():
                if not await self._lock_active_scheduler_rollout():
                    return self._rollout_mutation_error()
                while True:
                    existing = await self._db.fetchone(
                        """
                        SELECT id, next_run_at, idempotency_key,
                               scheduler_registration_nonce
                        FROM scheduled_tasks
                        WHERE agent_id = ?
                          AND (task_name = ? OR idempotency_key = ?)
                        ORDER BY CASE WHEN idempotency_key = ? THEN 0 ELSE 1 END,
                                 created_at ASC
                        LIMIT 1
                        """,
                        (
                            self._agent_id,
                            task_name,
                            stable_idempotency,
                            stable_idempotency,
                        ),
                    )
                    if existing is None:
                        return await self.schedule_add(
                            cron_expression=cron_expression,
                            task_name=task_name,
                            args_json=args_json,
                            idempotency_key=stable_idempotency,
                        )

                    # The prior registration owns this row only while no
                    # other host has relied on it.  Adopt the exact selected
                    # built-in before returning it to another registration
                    # (or a committed host), so that the original owner's
                    # later rollback cannot remove shared scheduler state.
                    # A retry by the same pending registration deliberately
                    # retains its marker: that registration still owns the
                    # row until onboarding commits.
                    existing_registration_nonce = existing[3]
                    pending_registration_nonce = (
                        self._pending_scheduler_registration_nonce()
                    )
                    if (
                        existing_registration_nonce is not None
                        and existing_registration_nonce
                        != pending_registration_nonce
                    ):
                        adopted = await adopt_scheduler_registration_ownership(
                            self._db,
                            task_id=existing[0],
                            agent_id=self._agent_id,
                            observed_registration_nonce=existing_registration_nonce,
                            pending_registration_nonce=pending_registration_nonce,
                        )
                        if not adopted:
                            # The first registration may have rolled the row
                            # back after our selection but before adoption.
                            # Do not report a vanished schedule as reusable.
                            # Recheck while retaining the rollout lock; if a
                            # competing host has not replaced the row, this
                            # iteration selects that replacement instead.
                            continue
                    return ToolResult.ok(
                        confirmation=(
                            f"Built-in schedule '{task_name}' already exists"
                        ),
                        data={
                            "success": True,
                            "task_id": existing[0],
                            "task_name": task_name,
                            "next_run_at": existing[1],
                            "existing": True,
                        },
                    )
        except Exception as error:
            if is_execution_control_error(error):
                raise
            logger.error(
                "Failed to ensure built-in schedule %s: %s",
                task_name,
                error,
            )
            return ToolResult.failed(str(error))

    async def shutdown(self):
        """Stop the background runner."""
        try:
            if self._runner:
                from kestrel_sovereign.agent.runtime_start import maintenance_boot_active

                await self._runner.stop(
                    publish_stopped=not maintenance_boot_active(self.agent),
                    status_owner=self.agent,
                )
        finally:
            # Source ownership must unwind even when runner cancellation is
            # propagated through the feature's bounded shutdown slice.
            await super().shutdown()

    # ------------------------------------------------------------------
    # Task executor — dispatches via SignalDispatcher (Phase 4 of #889)
    # ------------------------------------------------------------------

    async def _dispatch_scheduled_task(self, task_name: str, args: dict) -> Any:
        """SchedulerRunner executor — builds a Signal envelope per task
        and routes through the agent's SignalDispatcher.

        Returns whatever shape the runner expects from the legacy
        executor: a string (or a (text, outcome_signal) tuple). The
        translation lives in `_translate_signal_result`.

        The cron expression and task_execution_log shape are unchanged.
        Per-task mode (ACTION/ARTIFACT) and resource locks come from the
        SourceRegistration built in `signals/sources/scheduler.py`.
        """
        from kestrel_sdk.signals import Signal, SignalMode, Visibility
        from kestrel_sovereign.signals.sources.scheduler import (
            CRON_TASKS,
            cron_source_name,
        )

        # No tick may execute before the agent's post_all_features_loaded
        # barrier (#2474): a tool owner that loads later would otherwise be
        # indistinguishable from a missing one. Only an agent that explicitly
        # reports the barrier as incomplete is deferred.
        if getattr(self.agent, "_post_all_features_loaded_complete", None) is False:
            raise SchedulerDispatchNotReady(self._agent_id, task_name)

        # Fail closed at EXECUTION as well as creation (#3112 P1 follow-up).
        # The creation-time refusal in _create_schedule cannot reach rows that
        # were persisted by an earlier release, when a recurring row targeting
        # schedule_add_deadline was still valid. Such a legacy wrapper would
        # otherwise mint a fresh one-shot self_followup row every tick --
        # unbounded cognition turns from a row nobody can see is dangerous.
        # Both fallback branches below route to _lookup_and_run_tool, so this
        # check must precede them.
        if task_name in self._schedule_mutating_tool_names():
            logger.warning(
                "SchedulerFeature: refusing to execute schedule-mutating "
                "task %r (legacy row; see #3112). Remove or retarget it.",
                task_name,
            )
            # Structured, not a plain string (#3112 gate-2 P2). A str return
            # is classified "success" by SchedulerRunner._normalise_result, so
            # a legacy row refusing on every tick would be logged as a healthy
            # execution forever -- the exact "an accept that produces no turn
            # is worse than an explicit refusal" failure this feature's
            # docstring forbids, inverted into a refusal reported as an accept.
            #
            # status="failed" rather than ScheduledTaskOutcome.blocked: blocked
            # is reserved for permission-gate denials that pause and can be
            # resumed once the operator changes policy. Nothing an operator
            # toggles makes this row legal again -- it must be removed or
            # retargeted -- so pause_schedule stays False and the row keeps
            # failing visibly rather than going quiet.
            return ScheduledTaskOutcome(
                status="failed",
                result_text=(
                    f"Refused: '{task_name}' mutates schedules and cannot run "
                    f"as a scheduled task. This row predates the creation-time "
                    f"refusal; remove or retarget it."
                ),
            )

        # Fail closed at FIRE time as well as creation (#3112 gate-4 P1).
        # The creation-time refusal in _create_schedule is evaluated once,
        # against the mode in force when the row was written. Privacy mode is
        # mutable: a follow-up queued under full storage, followed by a
        # transition to EPHEMERAL / ISOLATED / DEIDENTIFIED before the
        # deadline, leaves a row whose persisted intent is conversation-derived
        # text the current mode forbids -- and firing it reads that text back
        # out of the raw scheduler database and into a cognition turn. A guard
        # that runs only at creation is a guard against the state at creation,
        # not against the state at use.
        #
        # Placed BEFORE the dispatcher/mode fallbacks below for the same reason
        # the schedule-mutating refusal above is: both fallbacks route to
        # _lookup_and_run_tool, which reads the same persisted intent, so a
        # guard placed after them is a guard with two ways around it.
        if task_name == SELF_FOLLOWUP_TASK_NAME:
            from kestrel_sovereign.features.storage_access import (
                hides_persisted_user_content,
            )

            if hides_persisted_user_content(self.agent):
                logger.warning(
                    "SchedulerFeature: refusing to fire %r -- privacy mode "
                    "changed to a volatile mode after the row was queued "
                    "(#3112 gate-4). The persisted intent is not read back "
                    "into a turn.",
                    task_name,
                )
                return ScheduledTaskOutcome(
                    status="failed",
                    result_text=(
                        f"refused: {task_name} was queued under a durable "
                        "privacy mode, but the current mode forbids reading "
                        "persisted conversation content back into a turn"
                    ),
                )

        # Resolve the task's mode BEFORE either direct-tool fallback below.
        # Both fallbacks exist to run a tool, and a COGNITION row has none by
        # construction — its whole point is to produce a turn. Sending one down
        # a tool path cannot succeed, and it does not fail loudly either:
        # `_lookup_and_run_tool` finds no tool, sees the name IS in CRON_TASKS,
        # and returns the benign "skipped: owning feature not loaded yet"
        # string meant for the startup-order race (#1796). The runner records
        # that as SUCCESS and terminalizes the one-shot, so the agent's
        # follow-up intention is consumed without a turn ever happening and
        # nothing anywhere reports a problem (#3112 gate-5 P2).
        #
        # That guard keys on "name is in CRON_TASKS" as a proxy for "this task
        # has a tool that will exist on a later tick". True for every member of
        # that table until this feature added the first one whose tool will
        # never exist. Deciding on the MODE — the property that actually makes
        # it different — is one guard on the real question rather than one per
        # door.
        mode_by_name = {name: mode for name, mode, _ in CRON_TASKS}
        mode = mode_by_name.get(task_name)

        dispatcher = getattr(self.agent, "dispatcher", None)
        if dispatcher is None:
            if mode is SignalMode.COGNITION:
                logger.error(
                    "SchedulerFeature: %r is a COGNITION task and there is no "
                    "dispatcher to deliver it; reporting a missed turn rather "
                    "than consuming the row via the direct-tool fallback.",
                    task_name,
                )
                return ScheduledTaskOutcome(
                    status="failed",
                    result_text=(
                        f"missed: {task_name} is a COGNITION task and requires "
                        "a dispatcher to produce a turn; none was available, so "
                        "no turn was delivered"
                    ),
                )
            # Fallback for partially-initialized agents (e.g. legacy
            # test fixtures): execute the tool directly without going
            # through the signal pipeline. Production agents always
            # have a dispatcher; this branch is defensive only.
            logger.warning(
                "SchedulerFeature: no dispatcher on agent, "
                "executing %r directly", task_name,
            )
            return await self._lookup_and_run_tool_under_hold(task_name, args)

        # A task that isn't in CRON_TASKS has no source registration — fall
        # back to direct tool execution rather than rejecting (preserves
        # backward compat for ad-hoc tools added via
        # `!schedule add <cron> <custom_tool>`).
        if mode is None:
            logger.info(
                "SchedulerFeature: %r has no source registration, "
                "executing directly", task_name,
            )
            return await self._lookup_and_run_tool_under_hold(task_name, args)

        if (
            mode is not SignalMode.COGNITION
            and task_name not in self._builtin_cron_handlers()
        ):
            # Checked here, outside the dispatcher, so the runner receives the
            # typed failure and its actionable text rather than the fixed
            # content-free text the source handler boundary substitutes. A
            # COGNITION task delegates to no tool -- the dispatcher renders its
            # prompt into a turn -- so it has no owner to require, and asking
            # would fail every follow-up as owner-unavailable.
            held_skip = await self._require_scheduled_tool_owner(task_name)
            if held_skip is not None:
                return held_skip

        # A row runs through whichever registration holds its source name when
        # it comes due. The schedule-time refusal (#3131) cannot reach a row
        # queued before a foreign contract took the name: one persisted on an
        # earlier boot, before a newly installed feature registered the name
        # first and kept this scheduler's OPTIONAL registration out as a
        # MISMATCH. Refuse it rather than render the persisted intent into a
        # turn under another feature's schema, prompt, trust and pre-turn
        # guard. An absent source is left to the dispatcher, which refuses it.
        if mode is SignalMode.COGNITION:
            source_name = cron_source_name(task_name)
            registry = getattr(self.agent, "signal_registry", None)
            registration = (
                registry.get(source_name) if registry is not None else None
            )
            if registration is not None and not self._is_scheduler_cron_contract(
                task_name, registration
            ):
                held_by = self._describe_source_holders(source_name)
                logger.warning(
                    "SchedulerFeature: refusing to fire %r -- %r is held by %s "
                    "with a contract this scheduler did not register "
                    "(prompt template %s); the row is not run through it "
                    "(#3131).",
                    task_name,
                    source_name,
                    held_by,
                    registration.prompt_template,
                )
                return ScheduledTaskOutcome(
                    status="failed",
                    result_text=(
                        f"refused: {source_name} is held by {held_by} with a "
                        "contract this scheduler did not register, so the "
                        "row was not run through it"
                    ),
                )

        payload = args or {}
        # A COGNITION cron task is a real turn, so it has to land somewhere a
        # human can see when it was scheduled from a chat window. The session
        # is read from the persisted row (written from the live turn binding
        # at schedule time), never from anything the fired payload could have
        # been talked into carrying — SIGNAL_SOURCES_GUIDE rules 1-5. An
        # unattended schedule has no session and stays INTERNAL/log-only.
        session_id = None
        visibility = Visibility.INTERNAL
        if mode == SignalMode.COGNITION:
            origin_session_id = str(payload.get("origin_session_id") or "").strip()
            if origin_session_id:
                session_id = origin_session_id
                visibility = Visibility.USER_VISIBLE

        signal = Signal(
            source=cron_source_name(task_name),
            kind="run",
            mode=mode,
            payload=payload,
            target_agent=self.agent.did,
            session_id=session_id,
            visibility=visibility,
        )
        result = await dispatcher.dispatch_signal(signal)
        return self._translate_signal_result(result, task_name)

    async def _lookup_and_run_tool_under_hold(
        self, task_name: str, args: dict
    ) -> Any:
        """Apply periodic-work Hold semantics to an unregistered tool unit."""

        held_skip = await self._held_skip(task_name)
        if held_skip is not None:
            return held_skip
        return await self._lookup_and_run_tool(task_name, args)

    async def _held_skip(self, task_name: str) -> Optional[str]:
        """Record and return the periodic-work held skip, or ``None`` if unheld.

        Used where the scheduler decides a unit without the dispatcher, which
        is otherwise where the Hold disposition is applied.
        """

        from kestrel_sovereign.hold import (
            HeldWorkDisposition,
            get_effective_hold_state,
        )
        from kestrel_sovereign.hold.metrics import record_held_work_disposition
        from kestrel_sovereign.signals.sources.scheduler import cron_source_name

        effective = await get_effective_hold_state(self.agent)
        if effective is None or not effective.held:
            return None
        record_held_work_disposition(
            disposition=HeldWorkDisposition.SKIPPED.value,
            source=cron_source_name(task_name),
        )
        # Match the registered-signal translation so SchedulerRunner
        # records a benign no-execution receipt, not a failed retry unit.
        return "skipped: dropped_quiet_hours (hold_skipped)"

    @staticmethod
    def _translate_signal_result(result, task_name: str) -> Any:
        """Map a SignalResult into the runner's expected return shape
        (str | (str, float) tuple | ScheduledTaskOutcome | None).

        - OK                    → action_result if ACTION, artifact if ARTIFACT
        - FAILED, DROPPED_VALIDATION, DROPPED_CYCLE
                                → raise RuntimeError → runner records
                                  status='failed'. These represent
                                  misconfiguration (bad args, cycle in
                                  the causation chain) — silently
                                  recording them as 'success' would
                                  hide real bugs.
        - DROPPED_RATE_LIMIT, DROPPED_QUIET_HOURS, COALESCED
                                → "skipped: <status>" string (success
                                  row; benign skip the operator can
                                  grep for in result_text) for ACTION and
                                  ARTIFACT. For COGNITION the same drop is
                                  recorded as status='missed' instead:
                                  the turn the schedule promised did not
                                  happen, and a dropped wake filed as
                                  'success' is exactly the silent no-op
                                  #3101 exists to prevent.
        """
        from kestrel_sdk.signals import SignalMode, Status

        if result.status == Status.OK:
            payload = (
                result.action_result if result.mode == SignalMode.ACTION
                else result.artifact
            )
            if isinstance(payload, ScheduledTaskOutcome):
                return payload
            # Tools may return a string, a (text, signal) tuple, a Dict,
            # or None. The runner JSON-stringifies non-tuple values for
            # task_execution_log.result_text. Pass through as-is so the
            # runner's existing handling (which keeps tuples for
            # outcome_signal extraction) keeps working.
            if isinstance(payload, tuple):
                return payload
            if isinstance(payload, str):
                return payload
            if payload is None:
                return None
            # Dict / other → JSON-encode here (matches the legacy
            # behavior of `json.dumps(result, default=str)` in the old
            # _execute_scheduled_task body).
            return json.dumps(payload, default=str)

        # Failure-equivalent drops — surface as exceptions so the
        # runner records status='failed'.
        if result.status in (
            Status.FAILED,
            Status.DROPPED_VALIDATION,
            Status.DROPPED_CYCLE,
        ):
            raise RuntimeError(
                f"dispatch {result.status.value} for {task_name}: "
                f"{result.error or 'unknown'}"
            )

        drop_text = f"{result.status.value} ({result.error or ''})".strip(" ()")

        # A dropped COGNITION dispatch means the scheduled turn never ran.
        # There is nothing benign about that: the schedule accepted work and
        # produced none. Record it under its own terminal status so it is
        # visible in schedule_history / schedule_list rather than filed
        # alongside genuine successes (#3101 requirement 4).
        if result.mode == SignalMode.COGNITION:
            return ScheduledTaskOutcome(
                status=MISSED_COGNITION_STATUS,
                result_text=(
                    f"missed: the scheduled {task_name} turn was dropped "
                    f"before it ran ({drop_text})."
                ),
            )

        return f"skipped: {drop_text}"

    # ------------------------------------------------------------------
    # Source-registration handlers
    # ------------------------------------------------------------------

    async def _run_tool_hook_gated(
        self, feature_name: str, agent_tool: Any, args: dict, *, feature: Feature,
        complete: Callable[[Any], Any] | None = None,
    ) -> Any:
        """Admit the original scheduled intent before hooks or tool effects."""
        from kestrel_sdk.resources import ResourceConflict
        from kestrel_sovereign.agent.tool_allowlist import registry_generation
        from kestrel_sovereign.features.base import feature_hook_name
        from kestrel_sovereign.tools.effect_invocation import run_scheduled_tool_operation

        from kestrel_sovereign.agent.tool_registry import _capture_tool_feature_registration

        host = self.agent
        selected_generation = registry_generation(host)
        require_scheduler = _capture_tool_feature_registration(host, None, self)
        require_feature = _capture_tool_feature_registration(host, agent_tool, feature)
        selected_function = getattr(agent_tool, 'func', agent_tool.execute)

        def validate_registration():
            require_scheduler()
            if require_feature is not None:
                require_feature()
            owner, current, _disabled, current_feature = self._resolve_scheduled_tool(agent_tool.name)
            same_tool = current is agent_tool or (current is not None
                and getattr(current, 'func', current.execute) == selected_function)
            if owner != feature_name or current_feature is not feature or not same_tool:
                raise ResourceConflict('Scheduled tool registration changed before execution')

        validate_registration()
        # Keep the original journal owner for previously admitted occurrences.
        # The policy identity is the feature the operator sees in the Console.
        permission_owner = feature_hook_name(feature)
        return await run_scheduled_tool_operation(host,
            feature_name=feature_name, tool_name=agent_tool.name, arguments=args,
            operation=lambda owned: self._run_tool_hook_gated_body(feature_name, agent_tool, owned,
                permission_owner=permission_owner, host=host, selected_generation=selected_generation,
                validate_registration=validate_registration, complete=complete))

    @host_approval_scope()
    async def _run_tool_hook_gated_body(
        self, feature_name: str, agent_tool: Any, args: dict, *,
        permission_owner: str, host: Any, selected_generation: int,
        validate_registration: Callable[[], None],
        complete: Callable[[Any], Any] | None,
    ) -> Any:
        """Run a feature tool on a scheduler tick through the SAME
        PRE_TOOL_USE / POST_TOOL_USE hook envelope the chat and subagent
        dispatch paths use (F245).

        Before this, scheduled feature-tool execution called
        ``agent_tool.execute(**args)`` directly, so ``SecurityHook``
        DENY/ASK policy and MODIFY redaction never fired — a DENY/ASK-
        gated tool executed unchecked on every tick. Now the security
        gate applies on every tick: a DENY or ASK decision becomes a
        structured blocked outcome (so the runner records the reason and
        pauses the schedule), and a MODIFY hook's redacted args are the ones
        actually passed to the tool. A DENY the hook manager produced because
        an enforcing hook failed is not a decision: it becomes a non-pausing
        ``hook_failed`` outcome instead (#3749).

        The arguments are coerced to the tool's declared types before the
        hooks see them, and a MODIFY rewrite the tool's wrapper would still
        coerce does not run, so the hooks authorize the binding the tool runs
        with (#3921).
        """
        from kestrel_sovereign.agent.direct_tool_arguments import (
            coerce_declared_tool_arguments,
            hook_rewrite_argument_error,
            refused_tool_result,
        )
        from kestrel_sovereign.tools.effect_journal import execute_tool_effect
        from kestrel_sovereign.signals.sources.scheduler import ScheduledToolResultFailure

        def finish(result):
            return complete(result) if complete is not None else result

        async def execute_approved(approved):
            result = await execute_tool_effect(host,
                registration=['scheduler', feature_name, agent_tool.name],
                arguments=approved, expected_generation=selected_generation,
                validate_registration=validate_registration,
                execute=lambda: agent_tool.execute(**approved))
            try:
                if hooks_manager is not None:
                    from kestrel_sdk.hooks.base import HookEvent, HookInput

                    post_input = HookInput(
                        session_id="scheduler",
                        hook_event_name=HookEvent.POST_TOOL_USE.value,
                        tool_name=agent_tool.name,
                        tool_input=approved,
                        feature_name=permission_owner,
                        tool_response=(
                            result if isinstance(result, dict) else {"result": str(result)}
                        ),
                    )
                    await hooks_manager.execute_hooks_parallel(HookEvent.POST_TOOL_USE, post_input)
            except BaseException as error:
                # Delivery remains inside the original journal, through hooks,
                # validation and serialization. Preserve its acknowledged claim
                # while fencing further effects in this same live turn.
                from kestrel_sovereign.tools.effect_journal import record_tool_effect_completion_failure

                raise record_tool_effect_completion_failure(host, error)
            try:
                return finish(result)
            except ScheduledToolResultFailure:
                # Validation delivered the tool's known failed result. This
                # is not uncertainty about its acknowledged effect/delivery.
                raise
            except BaseException as error:
                from kestrel_sovereign.tools.effect_journal import record_tool_effect_completion_failure

                raise record_tool_effect_completion_failure(host, error)

        # #3921: coerce before PRE_TOOL_USE, as every dispatch path does, so
        # the hooks authorize the binding the tool runs with. A value that
        # cannot be coerced fails as the tool's own wrapper would fail it.
        args, argument_error = coerce_declared_tool_arguments(
            agent_tool.name, agent_tool, args,
        )
        if argument_error is not None:
            return finish(refused_tool_result(agent_tool.name, argument_error))
        hooks_manager = getattr(host, "hooks_manager", None)
        effective_args = args
        if hooks_manager is not None:
            from kestrel_sdk.hooks.base import HookEvent, HookInput
            from kestrel_sovereign.hooks.decision_gate import (
                arguments_refusal, evaluate_blocking_decision,
            )

            pre_input = HookInput(
                session_id="scheduler",
                hook_event_name=HookEvent.PRE_TOOL_USE.value,
                tool_name=agent_tool.name,
                tool_input=args,
                feature_name=permission_owner,
            )
            pre_output = await hooks_manager.execute_hooks(
                HookEvent.PRE_TOOL_USE, pre_input,
            )
            # Resolve post-hook (redacted) args first — a MODIFY hook may
            # run before a later DENY hook; the effective args must be the
            # redacted form even on the block path.
            from kestrel_sovereign.hooks.decision_gate import decided_tool_input

            effective_args = decided_tool_input(pre_input, pre_output)

            # DENY and ASK both block the scheduled run. A scheduler tick has
            # no interactive approver, so return a structured blocked outcome
            # that the runner can persist and pause. Returning instead of
            # raising also keeps this expected policy state out of the signal
            # dispatcher's ERROR/traceback path (#2430).
            blocked = evaluate_blocking_decision(pre_output)
            if blocked is not None and blocked.failed_hook is not None:
                # The DENY is the hook manager failing closed because an
                # enforcing hook raised or timed out ("database is locked"),
                # not a policy decision. Fail closed for this tick only:
                # pausing on it left restart_coordinator off for days on every
                # agent the lock touched (#3749). The runner keeps the row
                # enabled, backs off the next attempt, and reports the task
                # through its failure marker once the failures repeat.
                logger.warning(
                    "Scheduler: tool %r not run on this tick because enforcing "
                    "hook %r failed; the schedule stays enabled and retries "
                    "on a later tick (%s)",
                    agent_tool.name, blocked.failed_hook, blocked.reason,
                )
                return finish(ScheduledTaskOutcome.hook_failed(
                    task_name=agent_tool.name,
                    reason=blocked.reason,
                ))
            if blocked is not None:
                # Only the structured cause is logged or kept: the hook's
                # reason is free-form and can repeat the call's arguments, so
                # neither this log line nor the outcome's persisted
                # result_text carries it (#3873).
                logger.warning(
                    "Scheduler: tool %r blocked on tick: hook %r decided %s",
                    agent_tool.name,
                    blocked.deciding_hook or "unknown",
                    blocked.decision.value,
                )
                return finish(ScheduledTaskOutcome.blocked(
                    task_name=agent_tool.name,
                    decision=blocked.decision.value,
                    hook=blocked.deciding_hook,
                ))

            # The hooks authorized ``effective_args``: a rewrite the tool's
            # wrapper would still coerce is not what it would run with, and
            # arguments that are not a JSON object could only fail once the
            # tool started (#4821). Neither is a permission decision, so
            # neither pauses the schedule: the tick fails and is reported.
            not_an_object = arguments_refusal(effective_args)
            rewrite_error = (
                not_an_object.reason if not_an_object is not None
                else hook_rewrite_argument_error(agent_tool.name, agent_tool, effective_args)
            )
            if rewrite_error is not None:
                logger.warning(
                    "Scheduler: tool %r not run on this tick: a PRE_TOOL_USE "
                    "hook rewrote its arguments to another type",
                    agent_tool.name,
                )
                return finish(refused_tool_result(agent_tool.name, rewrite_error))

            return await execute_approved(effective_args)

        return await execute_approved(effective_args)

    def _semantic_maintenance_required_for_training(self) -> bool:
        """Whether this agent has an operator-selected semantic phase.

        This mirrors the agent's sleep predicate without asking a scheduled
        consumer to infer a profile.  A validation-only maintenance
        configuration is still a governed semantic boundary and therefore
        gates corpus/training consumers too.
        """
        if (
            getattr(self.agent, "semantic_inference_configured", False) is True
            or getattr(self.agent, "semantic_maintenance_configured", False) is True
            or getattr(self.agent, "semantic_capabilities_configured", False) is True
        ):
            return True
        from kestrel_sovereign.knowledge.inference import InferenceProfile

        return isinstance(
            getattr(self.agent, "semantic_inference_profile", None),
            InferenceProfile,
        )

    async def _training_cycle_semantic_maintenance_gate(
        self,
    ) -> ScheduledTaskOutcome | None:
        """Block scheduled training unless durable semantic input is current.

        ``training_cycle`` is deliberately not part of the sleep cron: it can
        be scheduled independently, including before sleep's next run.  Its
        scheduler path must consequently enforce the same semantic data
        boundary as phase-ordered post-consolidation hooks.  This is a
        non-pausing block; a later maintenance completion should make the next
        regular training tick eligible without manual schedule repair.
        """
        if not self._semantic_maintenance_required_for_training():
            return None
        storage = getattr(self.agent, "storage", None)
        readiness = getattr(
            storage, "semantic_maintenance_training_readiness", None
        )
        if not callable(readiness):
            return ScheduledTaskOutcome(
                status="blocked",
                result_text=(
                    "blocked: training_cycle requires durable semantic "
                    "maintenance, but its governed status is unavailable"
                ),
            )
        try:
            state = await readiness(
                getattr(self.agent, "semantic_inference_profile", None),
                inference_limits=getattr(
                    self.agent, "semantic_inference_limits", None
                ),
                maintenance_limits=getattr(
                    self.agent, "semantic_maintenance_limits", None
                ),
                semantic_capabilities=getattr(
                    self.agent, "semantic_capabilities", None
                ),
            )
        except Exception as error:  # noqa: BLE001 - fail closed at the data boundary
            if is_execution_control_error(error):
                raise
            logger.warning(
                "Scheduler: semantic maintenance readiness failed for training_cycle: %s",
                type(error).__name__,
            )
            return ScheduledTaskOutcome(
                status="blocked",
                result_text=(
                    "blocked: training_cycle requires durable semantic "
                    "maintenance, but its status could not be verified"
                ),
            )
        if state.ready:
            return None
        return ScheduledTaskOutcome(
            status="blocked",
            result_text=(
                "blocked: training_cycle requires complete current semantic "
                f"maintenance ({state.reason or 'semantic_maintenance_unverified'})"
            ),
        )

    @staticmethod
    def _feature_enabled(feature: Any) -> bool:
        """Whether ``feature`` is live-enabled and safe for the scheduler to run.

        A soft-disabled feature stays in ``agent.features`` with
        ``enabled=False`` but has ALL of its live surfaces detached (tools,
        hooks, A2A agent, routes) by ``_unregister_feature_runtime``. The
        scheduler must treat it as absent so a persisted schedule can't invoke a
        disabled tool on a background tick (#2522) — the one execution path that
        never re-checks the orchestrator's own ``enabled`` gate. Mirrors that
        gate's ``getattr(feature, "enabled", True)`` exactly, so a feature that
        never set the flag (the normal booted state) stays executable.
        """
        return bool(getattr(feature, "enabled", True))

    def _declared_reason_codes(self, task_name: str) -> frozenset[str]:
        """The ``reason_code`` vocabulary the owner of ``task_name`` declared.

        This feature's own declaration applies by name (it owns every built-in
        task and its own tools). Any other feature's applies only to a tool it
        actually exposes, mirroring the ownership walk in
        :meth:`_lookup_raw_tool_result`: a feature cannot widen the vocabulary
        of a tool it does not own. ``tool_reason_codes`` is read by attribute
        (see ``Feature.tool_reason_codes``), so an out-of-tree feature that
        subclasses the SDK Feature declares it the same way. Nothing declared
        means nothing crosses.
        """
        own = self._reason_codes_declared_by(self).get(task_name)
        if own is not None:
            return own
        features = getattr(self.agent, "features", {})
        for feature in features.values():
            if not hasattr(feature, "get_tools") or not self._feature_enabled(feature):
                continue
            declared = self._reason_codes_declared_by(feature)
            if task_name not in declared:
                continue
            try:
                owned = {getattr(t, "name", None) for t in feature.get_tools()}
            except Exception as control_error:  # noqa: BLE001 - a broken feature can't block others
                if is_execution_control_error(control_error):
                    raise
                continue
            if task_name in owned:
                return declared[task_name]
        return frozenset()

    @staticmethod
    def _reason_codes_declared_by(feature: Any) -> Dict[str, frozenset[str]]:
        declared = getattr(feature, "tool_reason_codes", None)
        if not isinstance(declared, Mapping):
            return {}
        return {
            str(name): frozenset(c for c in codes if isinstance(c, str))
            for name, codes in declared.items()
            if isinstance(codes, (frozenset, set, list, tuple))
        }

    async def _lookup_and_run_tool(self, task_name: str, args: dict) -> Any:
        """Run a tool directly through the canonical scheduler result boundary.

        Source-registered tasks supply their completion policy to
        :meth:`_lookup_raw_tool_result`. Direct/custom schedules supply the
        same preparation here, before the original operation retires.
        """
        from kestrel_sovereign.signals.sources.scheduler import (
            _prepare_scheduled_tool_result,
        )

        return await self._lookup_raw_tool_result(task_name, args,
            lambda result: _prepare_scheduled_tool_result(task_name, result,
                declared_reason_codes=self._declared_reason_codes(task_name)))

    async def _lookup_raw_tool_result(self, task_name: str, args: dict,
        complete: Callable[[Any], Any] | None = None) -> Any:
        """Tool-lookup body shared by every cron source handler that
        delegates to a feature tool. This is the existing executor's
        tool-search logic, lifted out so the source registrations can
        invoke it without re-entering the dispatcher (which would loop).

        Every resolved tool runs through ``_run_tool_hook_gated`` so the
        PRE_TOOL_USE/POST_TOOL_USE hooks and the SecurityHook DENY/ASK
        gate fire on each tick (F245). Disabled features are skipped so a
        persisted schedule cannot invoke a soft-disabled tool (#2522)."""
        if task_name == "training_cycle":
            blocked = await self._training_cycle_semantic_maintenance_gate()
            if blocked is not None:
                return blocked
        owner_name, agent_tool, disabled_owner, feature = self._resolve_scheduled_tool(
            task_name
        )
        if agent_tool is not None:
            return await self._run_tool_hook_gated(owner_name, agent_tool, args,
                feature=feature, complete=complete)

        # A persisted schedule that names a tool owned by a NOW-disabled feature
        # must not execute it. Skip benignly rather than raising, so a disable
        # doesn't spam the execution log with a failure every tick; re-enabling
        # the feature restores execution on the next tick. Resolution prefers an
        # enabled owner, and a disabled one is distinguished from a genuinely
        # unknown task so the operator sees the real reason.
        if disabled_owner is not None:
            logger.info(
                "Scheduler: task %r is owned by disabled feature %r; "
                "skipping this tick", task_name, disabled_owner,
            )
            return (
                f"skipped: {task_name} owning feature {disabled_owner!r} "
                "is disabled"
            )

        # Scheduler ticks run only after the post_all_features_loaded barrier
        # (#2474), so an unresolvable built-in is not a late-loading owner:
        # it is missing. Never report that as a (skipped) success.
        from kestrel_sovereign.signals.sources.scheduler import CRON_TASKS

        if task_name in {name for name, _mode, _res in CRON_TASKS}:
            raise ScheduledTaskOwnerUnavailable(task_name)

        raise ValueError(f"Unknown task: {task_name}")

    def _resolve_scheduled_tool(
        self, task_name: str
    ) -> tuple[Optional[str], Optional[Any], Optional[str], Optional[Feature]]:
        """Resolve the tool a scheduled task names, as the executor would.

        Returns ``(owner_name, tool, disabled_owner_name, feature)``: the enabled owner
        and its tool when one exists (an enabled owner always wins), otherwise
        the name of a disabled feature exposing the tool, otherwise all None.
        """
        features = getattr(self.agent, "features", {})

        for feature in features.values():
            if not hasattr(feature, "get_tools"):
                continue
            if not self._feature_enabled(feature):
                # A disabled feature's tools are detached from every other live
                # surface; the scheduler skips it too.
                continue
            for agent_tool in feature.get_tools():
                if agent_tool.name == task_name:
                    return type(feature).__name__, agent_tool, None, feature

        # Also check our own tools (SchedulerFeature has !schedule
        # commands but they're not typically scheduled themselves).
        for agent_tool in self.get_tools():
            if agent_tool.name == task_name:
                return type(self).__name__, agent_tool, None, self

        for feature in features.values():
            if not hasattr(feature, "get_tools") or self._feature_enabled(feature):
                continue
            try:
                disabled_tools = feature.get_tools()
            except Exception as control_error:  # noqa: BLE001 - a broken feature can't block others
                if is_execution_control_error(control_error):
                    raise
                continue
            if any(getattr(t, "name", None) == task_name for t in disabled_tools):
                return (
                    None,
                    None,
                    getattr(feature, "name", type(feature).__name__),
                    feature,
                )
        return None, None, None, None

    async def _require_scheduled_tool_owner(
        self, task_name: str
    ) -> Optional[str]:
        """Fail a tool-delegating built-in whose owner is absent, before dispatch.

        A disabled owner is left to the lookup's benign disabled skip. A held
        agent returns the held skip instead of failing (#3377): this preflight
        runs before the dispatcher applies Hold, and no-execution under Hold is
        a skip, not a failure. ``None`` means dispatch may proceed.
        """
        _owner, agent_tool, disabled_owner, _feature = self._resolve_scheduled_tool(
            task_name
        )
        if agent_tool is None and disabled_owner is None:
            held_skip = await self._held_skip(task_name)
            if held_skip is not None:
                return held_skip
            raise ScheduledTaskOwnerUnavailable(task_name)
        return None

    #: Keys inside a persisted ``args_json`` that hold conversation-derived
    #: text. A volatile privacy mode promises this content does not outlive
    #: the session, so it must not be read back out of durable storage.
    CONVERSATION_DERIVED_ARG_KEYS: frozenset = frozenset({"intent"})

    def _redact_conversation_derived_args(
        self, task_name: str, args: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Strip conversation-derived fields when privacy forbids reading them.

        Creating a follow-up and firing one are both refused under EPHEMERAL /
        ISOLATED / DEIDENTIFIED. Reading one back was not, so the exact text
        those two guards protect came straight back out of ``args_json``
        (#3112 gate-5 P1).

        Redaction lives at the READ of the row rather than in each caller on
        purpose. ``schedule_list`` predates this feature and reads the same
        column with no privacy check on ``origin/main``; it became a
        disclosure path the moment its rows began carrying conversation
        content. Guarding only the new reader would leave the older, less
        obvious one open — and reader N+1 after that. This is the same
        reasoning already written into ``READ_ONLY_SCHEDULER_TOOLS`` about
        tool N+1 becoming a bypass wrapper.

        Returns the args unchanged outside a volatile mode, so the normal path
        pays a single boolean.
        """
        if task_name != SELF_FOLLOWUP_TASK_NAME or not args:
            return args
        from kestrel_sovereign.features.storage_access import (
            hides_persisted_user_content,
        )

        if not hides_persisted_user_content(self.agent):
            return args
        redacted = dict(args)
        for key in self.CONVERSATION_DERIVED_ARG_KEYS:
            if key in redacted:
                redacted[key] = ""
                redacted.setdefault("redacted_keys", []).append(key)
        return redacted

    #: Scheduler tools that only READ schedule state.  Everything this
    #: feature declares that is not listed here is treated as
    #: schedule-mutating and refused as a scheduled target.  The set is
    #: fail-closed on purpose: a new scheduler tool is refused until
    #: someone deliberately declares it read-only, so tool N+1 cannot
    #: silently become a bypass wrapper (#3112 P1).
    READ_ONLY_SCHEDULER_TOOLS: frozenset = frozenset(
        {
            "schedule_list",
            "schedule_history",
            "schedule_engagement",
            "schedule_self_followups",
        }
    )

    def _schedule_mutating_tool_names(self) -> set:
        """Return this feature's tools that can create or alter schedules.

        Derived from ``get_tools()`` rather than enumerated, so the refusal
        cannot drift from what the feature actually exposes.  See
        ``READ_ONLY_SCHEDULER_TOOLS`` for the fail-closed allowlist.
        """
        return {
            agent_tool.name
            for agent_tool in self.get_tools()
            if agent_tool.name not in self.READ_ONLY_SCHEDULER_TOOLS
        }

    def _scheduler_executable_task_names(self) -> set:
        """Return the set of task names the scheduler can actually run.

        Used by ``schedule_add`` to reject unknown names at creation time
        (#1618). A task is executable if it is one of:
          - a built-in cron source (``CRON_TASKS``), including the
            built-in-handler tasks like ``backup_snapshot`` and
            ``github_pr_watch`` that don't go through tool lookup;
          - a feature tool discoverable by ``_lookup_and_run_tool``
            (any loaded feature's ``get_tools()``);
          - one of this scheduler feature's own tools.

        Mirrors the resolution order of the runtime executor so the
        validation can't drift from what actually runs.
        """
        from kestrel_sovereign.signals.sources.scheduler import CRON_TASKS

        names: set = {name for name, _mode, _res in CRON_TASKS}

        features = getattr(self.agent, "features", {}) or {}
        for feature in features.values():
            if not hasattr(feature, "get_tools"):
                continue
            if not self._feature_enabled(feature):
                # A disabled feature's tools are not executable, so they are not
                # schedulable — mirrors the runtime executor's skip (#2522), so
                # schedule_add can't accept a name that would then be skipped
                # every tick.
                continue
            try:
                for agent_tool in feature.get_tools():
                    names.add(agent_tool.name)
            except Exception as control_error:
                if is_execution_control_error(control_error):
                    raise
                # A misbehaving feature must not block validation of
                # everything else; skip it -- but log it, because a
                # silent skip drops that feature's task names from the
                # "every currently-valid name" set that schedule_add's
                # rejection error promises (AGENTS.md), so an operator
                # would otherwise see a legitimate name rejected with no
                # trace of why.
                logger.warning(
                    "Feature %r get_tools() raised while collecting "
                    "scheduler task names; its task names are omitted "
                    "from the valid set (a schedule_add for them will be "
                    "rejected as unknown)",
                    getattr(feature, "name", type(feature).__name__),
                    exc_info=True,
                )
                continue

        for agent_tool in self.get_tools():
            names.add(agent_tool.name)

        return names - _AUTHORITY_BOUND_TASKS

    async def _scheduled_task_denied(self, task_name: str) -> bool:
        """Return True if ``task_name`` resolves to a feature tool the
        SecurityFeature permission store has set to ``DENY``.

        ``schedule_add`` uses this to reject a DENY-listed tool at creation
        time (F245) instead of persisting it and having the tick-path hook
        gate (``_run_tool_hook_gated``) fail every single tick. Resolution
        mirrors that executor: the owning feature is looked up by the same
        ``agent.features`` key SecurityFeature registered its permissions
        under, and the tool name is the ``@tool`` name.

        Built-in cron sources (``CRON_TASKS``) have no permission row and
        are never treated as denied here — they are operator-level scheduler
        primitives, not agent tools. On any lookup failure or a missing
        SecurityFeature this returns ``False`` (fail-open only for the
        *creation-time* check; the tick-path gate still fires at runtime).
        """
        features = getattr(self.agent, "features", {}) or {}
        security_feature = features.get("SecurityFeature")
        if security_feature is None:
            return False
        store = getattr(security_feature, "permission_store", None)
        if not store or not callable(getattr(store, "get_permission", None)):
            return False

        from kestrel_sovereign.features.security.permissions import PermissionLevel

        # Resolve the owning feature the SAME way SecurityFeature registered
        # its permissions: keyed by the agent.features name (feature.name).
        for feature_name, feature in features.items():
            if not hasattr(feature, "get_tools"):
                continue
            if not self._feature_enabled(feature):
                # A disabled feature's tool is not schedulable at all
                # (rejected by _scheduler_executable_task_names), so its
                # permission row is irrelevant here — skip it for consistency
                # with the runtime executor (#2522).
                continue
            try:
                tools = feature.get_tools()
            except Exception as control_error:
                if is_execution_control_error(control_error):
                    raise
                # A misbehaving feature must not block creation validation.
                continue
            for agent_tool in tools:
                if agent_tool.name == task_name:
                    try:
                        level = await store.get_permission(
                            feature_name, agent_tool.name
                        )
                    except Exception as control_error:
                        if is_execution_control_error(control_error):
                            raise
                        return False
                    return level == PermissionLevel.DENY
        return False

    async def _handle_backup_snapshot(self, args: dict) -> str:
        """ACTION handler for the `backup_snapshot` cron source. Hits
        the agent's sync service directly — there is no feature tool
        for this, so it can't go through the generic tool lookup.

        Uses ``snapshot_if_changed`` (#1674 P3) so a scheduled backup on an
        idle agent skips re-dumping an unchanged DB (notably the full S3
        upload), and sends a snapshot a shutdown recorded as owed even when
        the database looks unchanged (#4028). Explicit requests still call
        ``force_snapshot``; shutdown uploads nothing."""
        sync = getattr(self.agent, "_sync_service", None)
        if sync:
            snap = getattr(sync, "snapshot_if_changed", None) or sync.force_snapshot
            results = await snap()
            targets = {
                target: {
                    "success": result.success,
                    "bytes": result.bytes_synced,
                    "kind": result.kind,
                    # A destination a policy denied, or the unchanged-DB
                    # placeholder, was never called; it must not read as
                    # backed up. (A target whose content was already current
                    # was called and is a success.)
                    "attempted": result.attempted,
                }
                for target, result in results.items()
            }
            if not targets:
                return json.dumps(
                    {
                        "skipped": True,
                        "reason": "no sync targets configured",
                    }
                )
            attempted = {
                name: result
                for name, result in results.items()
                if result.attempted
            }
            failed = {
                name: result
                for name, result in attempted.items()
                if result.success is not True
            }
            payload: dict[str, Any] = {
                "success": not failed,
                "targets": targets,
            }
            if failed:
                # On failure the signal boundary raises and discards this
                # payload; two things survive it. The ``error`` string is
                # logged at the local diagnostic boundary, so it names each
                # failed target by kind with the error its target recorded
                # (type and message). The ``reason_code`` crosses into
                # signal_log.error, so it is one bounded token per shape,
                # where a bare "failed" said nothing for eighty consecutive
                # runs (#3189).
                described = sorted(
                    f"{result.kind or 'undeclared'} ({result.error})"
                    if result.error
                    else (result.kind or "undeclared")
                    for result in failed.values()
                )
                payload["error"] = "backup_snapshot_failed: " + ", ".join(described)
                if len(failed) == len(attempted):
                    payload["reason_code"] = "BACKUP_ALL_TARGETS_FAILED"
                elif len(failed) > 1:
                    payload["reason_code"] = "BACKUP_TARGETS_FAILED"
                else:
                    (result,) = failed.values()
                    payload["reason_code"] = backup_target_failure_code(result.kind)
            return json.dumps(payload, default=str)
        return json.dumps({
            "skipped": True,
            "reason": "no sync service configured",
        })

    async def _handle_sleep(self, args: dict) -> str | ScheduledTaskOutcome:
        """Built-in handler for the nightly ``sleep`` cron (#1674 P3).

        Runs the agent's single memory-maintenance cycle: reflection (via the
        subscribed ``sleep_hooks``), consolidation, and the forgetting
        deletion tier — all through ``MemorySystem.consolidate()``. Backups keep
        their own 4h disaster-recovery cadence, so this defaults to
        ``skip_export=True`` (override via the schedule's args JSON).

        Activity-gated: on an idle agent (no new messages since the last
        episode) the expensive reflection pass is skipped — directly addressing
        the "reflection every cycle even with no activity" waste. Consolidation
        still runs (cheap, and the time/decay-based forgetting tier rides it).
        """
        agent = self.agent
        if not hasattr(agent, "sleep"):
            return json.dumps({"skipped": True, "reason": "agent has no sleep()"})

        skip_export = bool(args.get("skip_export", True))
        skip_consolidation = bool(args.get("skip_consolidation", False))
        maintenance_only = skip_consolidation and skip_export
        # Caller can force reflection on/off; otherwise gate it on activity.
        if "skip_reflection" in args:
            skip_reflection = bool(args["skip_reflection"])
        else:
            skip_reflection = not await self._sleep_had_activity()

        try:
            report = await agent.sleep(
                skip_export=skip_export,
                skip_consolidation=skip_consolidation,
                skip_reflection=skip_reflection,
            )
        except Exception as control_error:  # noqa: BLE001
            if is_execution_control_error(control_error):
                raise
            # The local feature log is the trusted diagnostic boundary. The
            # scheduled result crosses into signal/task audit stores, where it
            # must remain content-free and bounded.
            logger.exception("[sleep] agent=%s cycle failed", self._agent_id)
            return ScheduledTaskOutcome(
                status="failed",
                result_text=json.dumps({"error": "sleep_failed"}),
                pause_schedule=False,
                reason_code="SLEEP_FAILED",
            )

        data = report.to_dict() if hasattr(report, "to_dict") else {}
        data["skip_reflection"] = skip_reflection
        semantic_maintenance = data.get("semantic_maintenance")
        semantic_status = (
            semantic_maintenance.get("status")
            if isinstance(semantic_maintenance, dict)
            else None
        )
        maintenance_skipped = (
            maintenance_only
            and not data.get("error")
            and semantic_status in {None, "complete", "no_op", "disabled"}
        )
        if maintenance_skipped:
            # ``SleepMixin.sleep`` still performs retention sweeping,
            # explicitly requested reflection, and semantic maintenance when
            # consolidation/export are disabled. Those phases do not count as
            # a completed consolidation/export in ``SleepReport.success``;
            # after running them successfully, represent that expected verdict
            # as a non-terminal scheduled skip.
            data["skipped"] = True
            data["reason"] = "consolidation and export were both skipped"
        consolidation_skipped = (
            data.get("success") is False
            and data.get("error") == "consolidation_skipped"
        )
        if consolidation_skipped:
            # SleepMixin uses this content-free error token when consolidation
            # is intentionally inapplicable (for example, a privacy mode that
            # forbids persistence). Preserve the report's verdict while making
            # the expected no-op explicit to the scheduler envelope.
            data["skipped"] = True
        result_text = json.dumps(data, default=str)
        if (
            data.get("success") is False
            and not consolidation_skipped
            and not maintenance_skipped
        ):
            # ``SleepReport.failure_reason()`` is the one resolution of "why
            # did this cycle fail" (the phase's recorded code, else the
            # maintenance unit's status); ``to_dict`` carries it. ``error``
            # is the composed human string; the only thing read from it here
            # is the exact skip token above, which ``_record_failure_code``
            # deliberately never records.
            return ScheduledTaskOutcome(
                status="failed",
                result_text=result_text,
                pause_schedule=False,
                reason_code=str(data.get("failure_reason") or ""),
            )
        return result_text

    async def _sleep_had_activity(self) -> bool:
        """Best-effort: has anything happened since the last episode?

        Returns True (don't skip) on ANY uncertainty so reflection is never
        wrongly skipped — the gate may only ever skip when confidently idle.

        Compares the newest conversation message against the newest episode by
        parsing both in Python: memory_episodes.created_at is ISO-with-`T`/tz
        (consolidator writes datetime.now(utc).isoformat()) while
        conversation_history.created_at is SQLite CURRENT_TIMESTAMP (space-
        separated, UTC). A raw SQL string `>` would mis-sort those formats and
        wrongly mark an active agent idle, so we normalize both to naive-UTC."""
        storage = getattr(self.agent, "storage", None)
        db = getattr(storage, "db", None)
        if db is None:
            return True
        try:
            last_msg_raw = await db.fetchval(
                "SELECT MAX(created_at) FROM conversation_history WHERE agent_id = ? AND deleted_at IS NULL",
                (self._agent_id,),
            )
            last_msg = self._parse_ts_utc(last_msg_raw)
            if last_msg is None:
                return False  # no messages at all → genuinely idle
            last_ep = self._parse_ts_utc(
                await db.fetchval(
                    "SELECT MAX(created_at) FROM memory_episodes WHERE agent_id = ?",
                    (self._agent_id,),
                )
            )
            # New message since the last episode (or no episode yet) → active.
            return last_ep is None or last_msg > last_ep
        except Exception as e:  # noqa: BLE001 - never wrongly skip on error
            if is_execution_control_error(e):
                raise
            logger.debug("[sleep] activity check failed (assuming active): %s", e)
            return True

    @staticmethod
    def _parse_ts_utc(value) -> Optional[datetime]:
        """Parse a stored timestamp (ISO-with-tz, space-separated, or native
        datetime) to a naive-UTC datetime for safe cross-format comparison.
        Returns None when absent/unparseable."""
        if value is None:
            return None
        dt = value if isinstance(value, datetime) else None
        if dt is None:
            try:
                dt = datetime.fromisoformat(str(value))
            except (ValueError, TypeError):
                return None
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt

    async def _run_trash_retention(self, args: dict) -> str:
        """Built-in handler for the ``trash_retention`` scheduled task (#764).

        Reads the ``[trash]`` section from ``kestrel.toml``, resolves the
        retention window for the agent's current privacy mode, computes
        the cutoff, and asks the storage facade to hard-purge soft-
        deleted rows past that cutoff. Returns a JSON summary so the
        task-execution log carries the per-run breakdown.

        Skips with a warning when the resolved retention is zero or
        negative — purging on a same-day cutoff would scrub rows the
        user might still be reaching for. Operators can disable the
        rail entirely with ``!schedule pause <task_id>``.

        Before the conversation sweep, and whatever it decides, the rail
        also expires terminal durable-signal history, operator-notice
        audit rows, and operational telemetry
        (:meth:`_purge_operational_telemetry`), each isolated from the others.

        Args:
            args: Optional overrides — supports ``max_rows`` (int) for
                the per-sweep cap of the conversation sweep. Empty dict is
                the common case.
        """
        from datetime import datetime, timedelta, timezone
        from kestrel_sovereign.storage.retention import (
            DEFAULT_MAX_ROWS_PER_SWEEP,
            agent_privacy_mode,
            load_trash_config,
            resolve_retention_days,
        )

        # Durable signal history has a source-specific deadline rather than
        # the conversation-trash policy below.  It shares this periodic
        # maintenance rail, but never lets a delivery-ledger failure block the
        # unrelated conversation sweep (or vice versa).
        durable_purged: Optional[int] = None
        dispatcher = getattr(self.agent, "dispatcher", None)
        if dispatcher is not None:
            purge_durable = getattr(
                dispatcher, "purge_expired_durable_deliveries", None
            )
            if callable(purge_durable):
                try:
                    durable_purged = await purge_durable()
                except Exception as exc:
                    if is_execution_control_error(exc):
                        raise
                    logger.warning(
                        "[retention] durable signal cleanup failed for agent=%s: %s",
                        self._agent_id,
                        exc,
                    )

        maintenance_summary = (
            {"durable_signal_events_purged": durable_purged}
            if durable_purged is not None
            else {}
        )

        # Operator-notice audit history (#2530) has its own per-row deadline
        # too. Same rail, same isolation rule: its failure never blocks the
        # conversation sweep below.
        notices_purged = await self._purge_operator_notice_audit()
        if notices_purged is not None:
            maintenance_summary = {
                **maintenance_summary,
                "operator_notices_purged": notices_purged,
            }

        # Operational telemetry (#3785): the rows the agent writes about
        # itself on a cadence. Same rail, same isolation rule.
        telemetry = await self._purge_operational_telemetry()
        if telemetry is not None:
            maintenance_summary = {
                **maintenance_summary,
                "telemetry_retention": telemetry,
            }

        storage = getattr(self.agent, "storage", None)
        if storage is None or not hasattr(storage, "purge_trash_older_than"):
            return json.dumps({
                "skipped": True,
                "reason": "storage facade missing purge_trash_older_than",
                **maintenance_summary,
            })

        config = load_trash_config()
        privacy_mode = agent_privacy_mode(self.agent)
        retention_days = resolve_retention_days(
            config=config, privacy_mode=privacy_mode,
        )
        if retention_days is None:
            logger.warning(
                "[retention] skipping agent=%s — config sets retention to "
                "a non-positive value (would purge instantly)",
                self._agent_id,
            )
            return json.dumps({
                "skipped": True,
                "reason": "non-positive retention window",
                "privacy_mode": privacy_mode,
                **maintenance_summary,
            })

        max_rows = int(args.get("max_rows") or DEFAULT_MAX_ROWS_PER_SWEEP)
        cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
        cutoff_iso = cutoff.replace(tzinfo=None).isoformat(sep=" ")

        try:
            purged = await storage.purge_trash_older_than(
                cutoff_iso, max_rows=max_rows, reason="retention-janitor",
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.warning(
                "[retention] agent=%s sweep failed: %s", self._agent_id, e,
            )
            return json.dumps({"error": str(e), **maintenance_summary})

        if purged:
            logger.info(
                "[retention.sweep] agent=%s privacy=%s window=%dd "
                "rows_purged=%d cap=%d",
                self._agent_id, privacy_mode, retention_days, purged, max_rows,
            )
        return json.dumps({
            "rows_purged": purged,
            "privacy_mode": privacy_mode,
            "retention_days": retention_days,
            "cutoff": cutoff_iso,
            "max_rows": max_rows,
            **maintenance_summary,
        })

    async def _purge_operational_telemetry(self) -> Optional[Dict[str, Any]]:
        """Age out this agent's operational telemetry (#3785).

        ``health_log``, ``task_execution_log`` and ``restart_status_events``
        are swept by the ``[telemetry_retention]`` windows; ``signal_log`` by
        the per-source ``retention_until`` stamped on each row. Each table is
        reported on its own: ``rows_purged`` (and ``capped`` when the sweep
        stopped at the per-table cap, so more may remain for the next run),
        ``kept`` when the operator keeps
        that table forever, ``absent`` when this agent never created it, or
        the ``error`` that table's sweep raised. One table's failure never
        stops the others.

        Returns ``None`` when there is no database or no agent identity to
        scope the sweep by.
        """
        db = getattr(self, "_db", None)
        if db is None:
            return None
        from kestrel_sovereign.features.health.feature import purge_health_log
        from kestrel_sovereign.features.restart_coordinator.event_store import (
            purge_events_before,
        )
        from kestrel_sovereign.features.scheduler.execution_log_retention import (
            purge_execution_log,
        )
        from kestrel_sovereign.features.storage_access import (
            AgentIdentityUnavailable,
            resolve_scoped_agent_did,
        )
        from kestrel_sovereign.storage.retention import load_telemetry_retention

        # Resolved outside the per-table catch-all, as the notice sweep does:
        # a missing identity is a named refusal, not an empty scope (#3251).
        try:
            agent_did = resolve_scoped_agent_did(self.agent)
        except AgentIdentityUnavailable:
            logger.warning(
                "[retention] operational telemetry cleanup skipped: "
                "agent identity unavailable"
            )
            return None

        policy = load_telemetry_retention()
        max_rows = policy.max_rows_per_sweep
        now = datetime.now(timezone.utc)
        report: Dict[str, Any] = {}
        sweeps = (
            ("health_log", purge_health_log),
            ("task_execution_log", purge_execution_log),
            ("restart_status_events", purge_events_before),
        )
        for table, purge in sweeps:
            cutoff = policy.cutoff(table, now)
            if cutoff is None:
                report[table] = {"kept": True}
                continue
            entry: Dict[str, Any] = {"retention_days": policy.days[table]}
            try:
                if not await db.table_exists(table):
                    report[table] = {"absent": True}
                    continue
                purged = await purge(
                    db, agent_id=agent_did, older_than=cutoff, max_rows=max_rows,
                )
            except Exception as exc:
                if is_execution_control_error(exc):
                    raise
                logger.warning(
                    "[retention] %s cleanup failed for agent=%s: %s",
                    table, self._agent_id, exc,
                )
                entry["error"] = str(exc)
            else:
                entry["rows_purged"] = purged
                if purged >= max_rows:
                    entry["capped"] = True
            report[table] = entry

        dispatcher = getattr(self.agent, "dispatcher", None)
        purge_signal_log = getattr(dispatcher, "purge_expired_signal_log", None)
        if callable(purge_signal_log):
            entry = {}
            try:
                purged = await purge_signal_log(max_rows=max_rows)
            except Exception as exc:
                if is_execution_control_error(exc):
                    raise
                logger.warning(
                    "[retention] signal_log cleanup failed for agent=%s: %s",
                    self._agent_id, exc,
                )
                entry["error"] = str(exc)
            else:
                entry["rows_purged"] = purged
                if purged >= max_rows:
                    entry["capped"] = True
            report["signal_log"] = entry

        purged_total = sum(
            entry.get("rows_purged", 0) for entry in report.values()
        )
        if purged_total:
            logger.info(
                "[retention.telemetry] agent=%s rows_purged=%d %s",
                self._agent_id, purged_total, report,
            )
        return report

    async def _purge_operator_notice_audit(self) -> Optional[int]:
        """Drop this agent's expired ``operator_notice_audit`` rows (#2530).

        Returns the row count, or ``None`` when the table is unreachable (no
        storage yet) or the sweep failed — the caller reports only what it
        observed.
        """
        raw_storage = getattr(self.agent, "_raw_storage", None)
        db = getattr(raw_storage, "db", None)
        if db is None:
            return None
        from kestrel_sovereign.features.storage_access import (
            AgentIdentityUnavailable,
            resolve_scoped_agent_did,
        )

        # Resolved outside the sweep's catch-all: a missing identity is a
        # named refusal, not an empty scope that purges nothing and is
        # reported as a failed sweep (#3251).
        try:
            agent_did = resolve_scoped_agent_did(self.agent)
        except AgentIdentityUnavailable:
            logger.warning(
                "[retention] operator notice audit cleanup skipped: "
                "agent identity unavailable"
            )
            return None
        try:
            from kestrel_sovereign.storage.operator_notice_store import (
                OperatorNoticeAuditStore,
            )

            store = OperatorNoticeAuditStore(db, agent_did)
            return await store.purge_expired()
        except Exception as exc:  # noqa: BLE001 - never block the sweep
            if is_execution_control_error(exc):
                raise
            logger.warning(
                "[retention] operator notice audit cleanup failed for "
                "agent=%s: %s",
                self._agent_id,
                exc,
            )
            return None

    # ------------------------------------------------------------------
    # wait_reconcile (Wave 2 of #1860)
    # ------------------------------------------------------------------

    async def _run_wait_reconcile(self, args: dict) -> str:
        """Built-in handler for the ``wait_reconcile`` scheduled task.

        Delegates to the agent's singleton :class:`WaitReconciler` (built
        lazily + cached on ``agent._wait_reconciler`` so its in-memory
        pending-task map survives across ticks). This is the generic
        successor to the talon-specific ``talon_monitor`` cron — it wakes
        the agent on ANY MonitorableWaitable provider's terminal handle.

        Returns a JSON summary so the task_execution_log carries the
        per-run delivery breakdown.

        Args:
            args: Unused (the reconciler enumerates the registry itself).
        """
        from kestrel_sovereign.waits.reconciler import run_wait_reconcile

        result = await run_wait_reconcile(self.agent)
        return json.dumps(result.data or {}, default=str)

    async def _run_bootstrap_timeout_check(self, args: dict) -> str:
        """Built-in handler for the optional bootstrap timeout watchdog."""
        from kestrel_sovereign.lifecycle_checks import warn_stale_bootstrap_pending

        threshold_seconds = int(args.get("threshold_seconds") or 3600)
        stale = await warn_stale_bootstrap_pending(
            self.agent,
            threshold_seconds=threshold_seconds,
            context="scheduler",
        )
        return json.dumps(
            stale or {
                "is_stale": False,
                "status": "ok",
                "threshold_seconds": threshold_seconds,
            },
            default=str,
        )

    # ------------------------------------------------------------------
    # github_pr_watch (#1618)
    # ------------------------------------------------------------------

    async def _ensure_pr_watch_table(self) -> None:
        """Lazily create the per-agent PR-watch fingerprint table."""
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS github_pr_watch_state (
                agent_id        TEXT NOT NULL,
                watch_key       TEXT NOT NULL,
                fingerprint     TEXT NOT NULL,
                normalized_json TEXT,
                updated_at      TEXT,
                PRIMARY KEY (agent_id, watch_key)
            )
            """
        )

    async def _load_pr_watch_state(self, watch_key: str):
        """Return ``(fingerprint, normalized_dict)`` for a watch, or
        ``(None, None)`` if this is the first observation."""
        await self._ensure_pr_watch_table()
        row = await self._db.fetchone(
            "SELECT fingerprint, normalized_json FROM github_pr_watch_state "
            "WHERE agent_id = ? AND watch_key = ?",
            (self._agent_id, watch_key),
        )
        if not row:
            return None, None
        normalized = None
        if row[1]:
            try:
                parsed = json.loads(row[1])
                normalized = parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                normalized = None
        return row[0], normalized

    async def _save_pr_watch_state(
        self, watch_key: str, fingerprint: str, normalized: dict
    ) -> None:
        """Upsert the latest observed fingerprint for a watch."""
        await self._ensure_pr_watch_table()
        now_iso = datetime.now(timezone.utc).isoformat()
        await self._db.execute(
            """
            INSERT INTO github_pr_watch_state
                (agent_id, watch_key, fingerprint, normalized_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(agent_id, watch_key) DO UPDATE SET
                fingerprint = excluded.fingerprint,
                normalized_json = excluded.normalized_json,
                updated_at = excluded.updated_at
            """,
            (
                self._agent_id,
                watch_key,
                fingerprint,
                json.dumps(normalized, default=str),
                now_iso,
            ),
        )

    # ------------------------------------------------------------------
    # ecosystem_discovery_watch (#2281)
    # ------------------------------------------------------------------

    async def _ensure_ecosystem_discovery_table(self) -> None:
        """Lazily create the per-agent discovery-watch fingerprint table."""
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS ecosystem_discovery_watch_state (
                agent_id        TEXT NOT NULL,
                watch_key       TEXT NOT NULL,
                fingerprint     TEXT NOT NULL,
                state_json      TEXT,
                updated_at      TEXT,
                PRIMARY KEY (agent_id, watch_key)
            )
            """
        )

    async def _load_ecosystem_discovery_state(self, watch_key: str):
        """Return ``(fingerprint, state_dict)`` for a discovery watch."""
        from kestrel_sovereign.signals.sources.ecosystem_discovery import (
            state_from_json,
        )

        await self._ensure_ecosystem_discovery_table()
        row = await self._db.fetchone(
            "SELECT fingerprint, state_json FROM ecosystem_discovery_watch_state "
            "WHERE agent_id = ? AND watch_key = ?",
            (self._agent_id, watch_key),
        )
        if not row:
            return None, None
        return row[0], state_from_json(row[1])

    async def _save_ecosystem_discovery_state(
        self, watch_key: str, fingerprint: str, state_json: str
    ) -> None:
        """Upsert the latest observed discovery fingerprint."""
        await self._ensure_ecosystem_discovery_table()
        now_iso = datetime.now(timezone.utc).isoformat()
        await self._db.execute(
            """
            INSERT INTO ecosystem_discovery_watch_state
                (agent_id, watch_key, fingerprint, state_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(agent_id, watch_key) DO UPDATE SET
                fingerprint = excluded.fingerprint,
                state_json = excluded.state_json,
                updated_at = excluded.updated_at
            """,
            (self._agent_id, watch_key, fingerprint, state_json, now_iso),
        )

    async def _dispatch_watch_wake(
        self,
        signal,
        *,
        watch_key: str,
        label: str,
        commit_checkpoint,
    ) -> Optional[dict]:
        """Enqueue a watcher wake and gate its fingerprint checkpoint on
        terminal delivery (#2532).

        Returns ``None`` once the wake is accepted and its checkpoint handed to
        a supervisor, or a dict of extra result fields describing why nothing
        was dispatched. ``commit_checkpoint`` is an argument-less coroutine
        function that advances the durable fingerprint; it runs **only** after
        the wake reaches ``Status.OK``.

        This does not await delivery inline. These watchers are cron ACTION
        handlers running inside a dispatcher worker: blocking one for the
        length of the COGNITION turn it just enqueued would hold a scheduler
        lease and one of the runner's bounded concurrency slots until the
        lease lapsed, starving every other due task and risking a duplicate
        claim. So the wait is handed to a feature-owned supervisor, the shape
        ``RestartCoordinatorFeature`` uses for ``restart.completed``. On any
        non-``OK`` terminal state (or a cancelled dispatch, or a tooling
        error) the fingerprint simply never advances, so the next poll
        re-detects the same change and dispatches again.
        """
        from kestrel_sovereign.signals.delivery import supervise_terminal_delivery

        dispatcher = getattr(self.agent, "dispatcher", None)
        if dispatcher is None or not hasattr(dispatcher, "enqueue_signal"):
            return {
                "blocked": "no_dispatcher",
                "reason": "agent has no signal dispatcher",
            }

        # A prior wake for this watch is still settling. The baseline still
        # holds the old fingerprint (that is the point), so re-dispatching now
        # would enqueue a duplicate wake every tick until the turn returns.
        if watch_key in self._inflight_watch_deliveries:
            return {
                "blocked": "delivery_in_flight",
                "reason": (
                    "a prior wake for this watch has not reached terminal "
                    "delivery yet"
                ),
            }

        try:
            enq = dispatcher.enqueue_signal(signal)
            handle = await enq if hasattr(enq, "__await__") else enq
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.warning("%s: enqueue_signal raised: %s", label, e)
            return {
                "blocked": "dispatch_error",
                "error": f"{type(e).__name__}: {e}",
            }

        self._inflight_watch_deliveries.add(watch_key)
        try:
            supervise_terminal_delivery(
                self,
                handle,
                label=label,
                task_name=f"watch_checkpoint:{watch_key}",
                on_delivered=commit_checkpoint,
                on_settled=lambda: self._inflight_watch_deliveries.discard(
                    watch_key
                ),
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            # No supervisor means nothing will ever advance the checkpoint,
            # and leaving the in-flight guard set would wedge this watch for
            # the process lifetime. Release it and report honestly.
            self._inflight_watch_deliveries.discard(watch_key)
            logger.warning(
                "%s: could not own the delivery supervisor: %s", label, e,
            )
            return {
                "blocked": "dispatch_error",
                "error": f"{type(e).__name__}: {e}",
            }
        return None

    def _owned_watch_target_agent(self, requested_notify: Any = None) -> str:
        """Return the durable identity of this scheduler's owning agent.

        Watchers enqueue on this agent's dispatcher, so they can only wake this
        agent.  A legacy ``notify`` argument is not a routing seam and must not
        be allowed to stamp some peer into the signal/causation chain while the
        local dispatcher still invokes its owner.
        """

        target = next(
            (
                candidate.strip()
                for candidate in (
                    getattr(self, "_agent_id", None),
                    getattr(self.agent, "did", None),
                    getattr(self.agent, "agent_id", None),
                )
                if isinstance(candidate, str) and candidate.strip()
            ),
            None,
        )
        if target is None:
            raise RuntimeError("Scheduler watcher has no durable owning agent identity")
        if requested_notify is not None and requested_notify != target:
            logger.warning(
                "Ignoring cross-agent watcher notify target; local scheduler "
                "wakes only its owning agent"
            )
        return target

    async def _run_ecosystem_discovery_watch(self, args: dict) -> str:
        """Run stale-work/red-CI discovery and wake on actionable changes.

        Args:
            tool: required feature-owned discovery tool name.
            tool_args: kwargs passed to that tool. Any top-level args other
                than watcher control keys are also forwarded for convenience.
            watch_key: optional dedupe key. Defaults to tool + repo/filter args.
            notify: deprecated compatibility field; ignored. This local watcher
                always wakes the scheduler's owning agent.
            max_findings: maximum findings included in the cognition payload.
        """
        from kestrel_sovereign.signals.sources.ecosystem_discovery import (
            build_signal_for_discovery_findings,
            evaluate_discovery_watch,
            state_to_json,
        )

        tool_name = str(args.get("tool") or "").strip()
        if not tool_name:
            return json.dumps({
                "signaled": False,
                "blocked": "configuration",
                "error": "ecosystem_discovery_watch requires a non-empty tool",
            })
        control_keys = {"tool", "tool_args", "watch_key", "notify", "max_findings"}
        tool_args = dict(args.get("tool_args") or {})
        for key, value in args.items():
            if key not in control_keys:
                tool_args.setdefault(key, value)

        repo = str(tool_args.get("repo") or tool_args.get("repository") or "")
        try:
            max_findings = int(args.get("max_findings") or 20)
        except (TypeError, ValueError):
            max_findings = 20

        watch_key = str(
            args.get("watch_key")
            or f"{tool_name}:{repo or json.dumps(tool_args, sort_keys=True, default=str)}"
        )

        try:
            raw_result = await self._lookup_and_run_tool(tool_name, tool_args)
        except Exception as e:
            if is_execution_control_error(e):
                raise
            return json.dumps({
                "signaled": False,
                "blocked": "tool_error",
                "error": f"{type(e).__name__}: {e}",
                "watch_key": watch_key,
                "tool": tool_name,
            })

        last_fp, last_state = await self._load_ecosystem_discovery_state(watch_key)
        decision = evaluate_discovery_watch(
            raw_result,
            last_fingerprint=last_fp,
            last_state=last_state,
            default_repo=repo,
            max_findings=max_findings,
        )
        state_json = state_to_json(decision.state)

        if not decision.should_signal:
            # Same hold as the PR watch above: a prior poll's wake may still
            # be in flight, and advancing the fingerprint underneath it
            # destroys the baseline that wake would retry from (#2532).
            if (
                f"ecosystem_discovery:{watch_key}"
                in self._inflight_watch_deliveries
            ):
                return json.dumps({
                    "signaled": False,
                    "reason": decision.reason,
                    "watch_key": watch_key,
                    "checkpoint": "held_delivery_in_flight",
                })
            await self._save_ecosystem_discovery_state(
                watch_key, decision.state.fingerprint, state_json,
            )
            return json.dumps({
                "signaled": False,
                "reason": decision.reason,
                "watch_key": watch_key,
                "findings_count": len(decision.state.findings),
            })

        target = self._owned_watch_target_agent(args.get("notify"))
        signal = build_signal_for_discovery_findings(
            watch_key=watch_key,
            tool_name=tool_name,
            decision=decision,
            target_agent=str(target),
        )

        async def _commit_checkpoint() -> None:
            await self._save_ecosystem_discovery_state(
                watch_key, decision.state.fingerprint, state_json,
            )

        blocked = await self._dispatch_watch_wake(
            signal,
            watch_key=f"ecosystem_discovery:{watch_key}",
            label=f"ecosystem_discovery_watch[{watch_key}]",
            commit_checkpoint=_commit_checkpoint,
        )
        if blocked is not None:
            return json.dumps({
                "signaled": False,
                **blocked,
                "watch_key": watch_key,
                "findings_count": len(decision.state.findings),
            })

        return json.dumps({
            "signaled": True,
            # Accepted onto the queue, not yet delivered. The fingerprint
            # advances only when the wake reaches Status.OK (#2532).
            "checkpoint": "pending_delivery",
            "reason": decision.reason,
            "watch_key": watch_key,
            "findings_count": len(decision.state.findings),
        })

    async def _run_github_pr_watch(self, args: dict) -> str:
        """Built-in handler for the ``github_pr_watch`` cron task (#1618).

        Polls a single GitHub PR/issue, fingerprints the watched fields,
        and enqueues one ``github.pr_activity`` COGNITION signal only when
        a relevant change is detected. A no-op poll emits nothing.

        Reports ``blocked: auth`` / ``blocked: network`` distinctly from a
        no-change poll so a bad token or flaky network is never silently
        read as "nothing happened". The persisted fingerprint is NOT
        advanced on a blocked poll, so the next successful poll still sees
        the real delta. It is likewise not advanced when the wake is merely
        accepted onto the queue — only terminal ``Status.OK`` advances it
        (#2532), so a failed/dropped wake is re-detected next poll instead
        of being silently checkpointed away.

        Args (from the scheduled task's args_json):
            repo: ``owner/name`` of the repository.
            pr / issue / number: the PR or issue number to watch.
            triggers: optional list of change categories that wake the
                agent (default: state, merge, comments, checks). Pass
                ``["any"]`` to wake on every fingerprint change.
            notify: deprecated compatibility field; ignored. This local watcher
                always wakes the scheduler's owning agent.
        """
        from kestrel_sovereign.features.strategic_memory.github_integration import (
            get_github_token,
        )
        from kestrel_sovereign.signals.sources.github_pr_watch import (
            PRWatchAuthError,
            PRWatchNetworkError,
            build_signal_for_pr_change,
            evaluate_pr_watch,
            fetch_pr_state,
        )

        repo = args.get("repo")
        # PRs and issues share one numbering space but live behind different
        # API endpoints, so we track which arg supplied the number. An
        # explicit 'issue' (without 'pr') fetches /issues/{n}; everything
        # else fetches /pulls/{n}.
        if args.get("pr"):
            number = args.get("pr")
            kind = "pr"
        elif args.get("issue"):
            number = args.get("issue")
            kind = "issue"
        else:
            number = args.get("number")
            kind = "pr"
        if not repo or not number:
            return json.dumps({
                "signaled": False,
                "error": (
                    "github_pr_watch requires 'repo' and one of "
                    "'pr'/'issue'/'number' in args"
                ),
            })

        try:
            number_int = int(number)
        except (TypeError, ValueError):
            return json.dumps({
                "signaled": False,
                "error": f"PR/issue number must be an integer, got {number!r}",
            })

        watch_key = f"{repo}#{number_int}"
        triggers = args.get("triggers")

        token = get_github_token()
        if not token:
            return json.dumps({
                "signaled": False,
                "blocked": "auth",
                "reason": "no GITHUB_TOKEN available",
                "watch_key": watch_key,
            })

        try:
            raw_state = await fetch_pr_state(repo, number_int, token=token, kind=kind)
        except PRWatchAuthError as e:
            return json.dumps({
                "signaled": False,
                "blocked": "auth",
                "error": str(e),
                "watch_key": watch_key,
            })
        except PRWatchNetworkError as e:
            return json.dumps({
                "signaled": False,
                "blocked": "network",
                "error": str(e),
                "watch_key": watch_key,
            })

        last_fp, last_normalized = await self._load_pr_watch_state(watch_key)
        decision = evaluate_pr_watch(
            raw_state,
            last_fingerprint=last_fp,
            last_normalized=last_normalized,
            triggers=triggers,
        )
        if not decision.should_signal:
            # Advance the baseline for first observations and filtered/no-op
            # changes. Signal-worthy changes advance only after their wake
            # reaches terminal Status.OK (#2532): enqueue acceptance is not
            # delivery, and advancing on it would mark the event handled and
            # permanently drop a wake the dispatcher went on to fail or drop.
            #
            # "This poll dispatched nothing" is NOT the same as "no delivery
            # is pending". A PRIOR poll's wake can still be in flight, and
            # overwriting the baseline underneath it destroys the state that
            # wake would have been retried from — a comment added (signal,
            # baseline held) then removed (no-op, updated_at moved) would
            # silently strand the matching event. Hold the baseline until the
            # in-flight delivery settles; the next poll advances it.
            if f"github_pr:{watch_key}" in self._inflight_watch_deliveries:
                return json.dumps({
                    "signaled": False,
                    "reason": decision.reason,
                    "watch_key": watch_key,
                    "checkpoint": "held_delivery_in_flight",
                })
            await self._save_pr_watch_state(
                watch_key, decision.fingerprint, decision.normalized,
            )
            return json.dumps({
                "signaled": False,
                "reason": decision.reason,
                "watch_key": watch_key,
                "changed": sorted(decision.changed),
            })

        target = self._owned_watch_target_agent(args.get("notify"))
        signal = build_signal_for_pr_change(
            repo=repo,
            number=number_int,
            decision=decision,
            target_agent=str(target),
            html_url=str(raw_state.get("html_url", "")),
        )

        async def _commit_checkpoint() -> None:
            await self._save_pr_watch_state(
                watch_key, decision.fingerprint, decision.normalized,
            )

        blocked = await self._dispatch_watch_wake(
            signal,
            watch_key=f"github_pr:{watch_key}",
            label=f"github_pr_watch[{watch_key}]",
            commit_checkpoint=_commit_checkpoint,
        )
        if blocked is not None:
            return json.dumps({
                "signaled": False,
                **blocked,
                "watch_key": watch_key,
                "changed": sorted(decision.matched),
            })

        return json.dumps({
            "signaled": True,
            # Accepted onto the queue, not yet delivered. The fingerprint
            # advances only when the wake reaches Status.OK (#2532).
            "checkpoint": "pending_delivery",
            "reason": decision.reason,
            "watch_key": watch_key,
            "changed": sorted(decision.matched),
        })

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @tool(
        "schedule_list",
        "List all scheduled tasks for this agent",
        category=ToolCategory.UTILITY,
        command_prefix="!schedule list",
    )
    async def schedule_list(self) -> ToolResult:
        """
        List all scheduled tasks for the current agent.
        """
        if not self._db:
            return ToolResult.failed("Database not available")

        try:
            schedule_now = await scheduler_database_clock(self._db)
            rows = await self._db.fetchall(
                f"""
                SELECT id, task_name, cron_expression, args_json,
                       enabled, last_run_at, next_run_at, created_at,
                       schedule_kind, run_at, timezone_name, misfire_policy,
                       misfire_grace_seconds, idempotency_key, lease_owner,
                       lease_expires_at, attempt_count, terminal_status, terminal_at,
                       scheduler_rollout_fenced, scheduler_claim_fenced,
                       {FAILURE_STREAK_PROJECTION},
                       {LEGACY_SCHEDULER_PAUSE_PROJECTION},
                       {PAUSE_CAUSE_PROJECTION}
                FROM scheduled_tasks
                WHERE agent_id = ?
                ORDER BY created_at ASC
                """,
                (self._agent_id,),
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("Failed to list scheduled tasks: %s", e)
            return ToolResult.failed(str(e))

        # Honesty: parse args_json defensively. If a row has malformed
        # JSON (legacy or hand-edited DB), record it as a load_error
        # rather than letting the exception abort the entire list and
        # tank direct in-process callers (e.g. default-schedule setup).
        tasks = []
        load_errors = []
        failing_count = 0
        for row in rows:
            args: Dict[str, Any] = {}
            raw_args = row[3]
            if raw_args:
                try:
                    parsed = json.loads(raw_args)
                    args = parsed if isinstance(parsed, dict) else {}
                    # Same redaction as schedule_self_followups: this reader
                    # is older and returns the same column (#3112 gate-5 P1).
                    args = self._redact_conversation_derived_args(row[1], args)
                    if not isinstance(parsed, dict):
                        load_errors.append({
                            "task_id": row[0],
                            "error": "args_json is not a JSON object",
                        })
                except json.JSONDecodeError as e:
                    load_errors.append({
                        "task_id": row[0],
                        "error": f"args_json malformed: {e}",
                    })
            # Rows shorter than the full projection are legacy test/upgrade
            # rows that predate the streak; they have none to report.
            streak_values = row[21:21 + FAILURE_STREAK_PROJECTION_WIDTH]
            legacy_pause_index = 21 + FAILURE_STREAK_PROJECTION_WIDTH
            pause_cause_index = legacy_pause_index + 1
            consecutive_failures, failure_marker = (
                failure_streak_view(streak_values, agent=self.agent)
                if len(streak_values) == FAILURE_STREAK_PROJECTION_WIDTH
                else (0, None)
            )
            if failure_marker is not None:
                failing_count += 1
            tasks.append({
                "id": row[0],
                "task_name": row[1],
                "cron_expression": row[2],
                "args": args,
                "enabled": bool(row[4]),
                "last_run_at": row[5],
                "next_run_at": row[6],
                "created_at": row[7],
                # Keep eight-column legacy rows readable during an in-place
                # upgrade (the runner applies the additive migration at boot).
                "schedule_kind": row[8] if len(row) > 8 and row[8] else "cron",
                "run_at": row[9] if len(row) > 9 else None,
                "timezone": row[10] if len(row) > 10 and row[10] else "UTC",
                "misfire_policy": row[11] if len(row) > 11 and row[11] else "skip",
                "misfire_grace_seconds": row[12] if len(row) > 12 else None,
                "idempotency_key": row[13] if len(row) > 13 else None,
                "lease_owner": row[14] if len(row) > 14 else None,
                "lease_expires_at": row[15] if len(row) > 15 else None,
                "attempt_count": row[16] if len(row) > 16 else 0,
                "terminal_status": row[17] if len(row) > 17 else None,
                "terminal_at": row[18] if len(row) > 18 else None,
                "disablement": self._schedule_disablement(
                    enabled=bool(row[4]),
                    schedule_kind=(
                        row[8] if len(row) > 8 and row[8] else "cron"
                    ),
                    terminal_status=row[17] if len(row) > 17 else None,
                    database_now=schedule_now,
                    rollout_fenced=bool(row[19]) if len(row) > 19 else False,
                    claim_fenced=bool(row[20]) if len(row) > 20 else False,
                    lease_owner=row[14] if len(row) > 14 else None,
                    lease_expires_at=row[15] if len(row) > 15 else None,
                    legacy_scheduler_pause=(
                        bool(row[legacy_pause_index])
                        if len(row) > legacy_pause_index
                        else False
                    ),
                    pause_cause=PauseCause.from_row(
                        row[
                            pause_cause_index:
                            pause_cause_index + PAUSE_CAUSE_PROJECTION_WIDTH
                        ]
                    ),
                ),
                # Repeated-failure visibility (#3280): the current streak, and
                # the marker the runner records once it reaches the threshold.
                "consecutive_failures": consecutive_failures,
                "failure_marker": failure_marker,
            })

        from kestrel_sovereign.features.scheduler.status import (
            is_supersedable,
            scheduler_status,
            scheduler_status_parameters,
            superseded_disablement,
            superseding_schedules,
        )

        # A pause that a re-registration replaced is history, as status
        # reports it (#3873).
        try:
            replacements = await superseding_schedules(
                self._db,
                [
                    task["id"] for task in tasks
                    if is_supersedable(task["disablement"])
                ],
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("Failed to list scheduled tasks: %s", e)
            return ToolResult.failed(str(e))
        for task in tasks:
            replacement = replacements.get(task["id"])
            if replacement is not None:
                task["disablement"] = superseded_disablement(
                    task["disablement"], superseded_by=replacement
                )

        try:
            liveness = await scheduler_status(
                self._db,
                agent_id=self._agent_id,
                **scheduler_status_parameters(self),
            )
        except Exception as error:
            if is_execution_control_error(error):
                raise
            logger.warning(
                "Failed to inspect scheduler runtime status: %s",
                type(error).__name__,
            )
            liveness = {
                "state": "inspection_failed",
                "status": "fail",
                "enabled_count": None,
                "telemetry_received": False,
                "error_type": type(error).__name__,
            }
        data: Dict[str, Any] = {
            "tasks": tasks,
            "count": len(tasks),
            "failing_count": failing_count,
            "scheduler_status": liveness,
        }
        confirmation = (
            f"Listed {len(tasks)} scheduled task(s); "
            f"scheduler={liveness['state']} enabled={liveness['enabled_count']}"
        )
        if failing_count:
            confirmation += (
                f"; {failing_count} failing repeatedly (see failure_marker)"
            )

        if load_errors:
            data["load_errors"] = load_errors
            return ToolResult.partial(
                confirmation=confirmation,
                error=(
                    f"{len(load_errors)} task(s) had unparseable args_json "
                    "and were listed with empty args; check the DB rows for "
                    "ids in load_errors"
                ),
                data=data,
            )

        return ToolResult.ok(confirmation=confirmation, data=data)

    @staticmethod
    def _schedule_disablement(
        *, enabled: bool, schedule_kind: str,
        terminal_status: Optional[str], database_now: datetime,
        rollout_fenced: bool, claim_fenced: bool,
        lease_owner: Optional[str] = None,
        lease_expires_at: Optional[str] = None,
        legacy_scheduler_pause: bool = False,
        pause_cause: Optional[PauseCause] = None,
    ) -> Dict[str, Any]:
        from kestrel_sovereign.features.scheduler.status import (
            classify_disablement,
        )

        return classify_disablement(
            enabled=enabled,
            schedule_kind=schedule_kind,
            terminal_status=terminal_status,
            database_now=database_now,
            rollout_fenced=rollout_fenced,
            claim_fenced=claim_fenced,
            lease_owner=lease_owner,
            lease_expires_at=lease_expires_at,
            legacy_scheduler_pause=legacy_scheduler_pause,
            pause_cause=pause_cause,
        )

    @tool(
        "schedule_add",
        "Add a new scheduled task with a cron expression",
        category=ToolCategory.UTILITY,
        command_prefix="!schedule add",
    )
    async def schedule_add(
        self,
        cron_expression: str,
        task_name: str,
        args_json: str = "{}",
        timezone_name: str = "UTC",
        misfire_policy: str = "skip",
        misfire_grace_seconds: Optional[int] = None,
        idempotency_key: Optional[str] = None,
    ) -> ToolResult:
        """
        Add a new scheduled task.

        Args:
            cron_expression: Cron expression (5 fields) or alias like @daily, @hourly
            task_name: Name of a registered scheduler-executable task — a
                built-in cron source (e.g. memory_consolidate, wait_reconcile,
                github_pr_watch) or a loaded feature tool. Unknown names are
                rejected so they can't silently fail every tick (#1618).
            args_json: JSON-encoded arguments to pass to the tool (default: {})
            timezone_name: IANA timezone for local cron matching (default UTC).
                Spring DST gaps are skipped; a fall DST fold runs once at the
                earlier local occurrence.
            misfire_policy: ``skip`` (legacy default), ``fire_once``, or
                ``catch_up``.  ``skip`` honors ``misfire_grace_seconds``;
                ``fire_once`` executes one late occurrence then re-anchors;
                ``catch_up`` advances from the missed occurrence.
            misfire_grace_seconds: Per-schedule override; omit to inherit the
                operator's scheduler default.
            idempotency_key: Stable schedule key.  Omit only for backwards
                compatibility; the scheduler generates and persists one before
                the first occurrence can run.
        """
        try:
            parse(cron_expression)
            get_timezone(timezone_name)
        except CronParseError as e:
            return ToolResult.failed(f"Invalid cron expression or timezone: {e}")

        return await self._create_schedule(
            task_name=task_name,
            args_json=args_json,
            cron_expression=cron_expression,
            next_run_at=None,
            schedule_kind="cron",
            run_at=None,
            timezone_name=timezone_name,
            misfire_policy=misfire_policy,
            misfire_grace_seconds=misfire_grace_seconds,
            idempotency_key=idempotency_key,
        )

    @tool(
        "schedule_add_deadline",
        "Add a one-shot scheduled task that fires once at an absolute deadline "
        "(run_at) or after a relative delay (delay_seconds). Use "
        "task_name='self_followup' with {\"intent\": \"...\"} in args_json to "
        "schedule your own follow-up turn",
        category=ToolCategory.UTILITY,
        command_prefix="!schedule deadline",
    )
    async def schedule_add_deadline(
        self,
        run_at: str = "",
        task_name: str = "",
        args_json: str = "{}",
        misfire_policy: str = "fire_once",
        misfire_grace_seconds: Optional[int] = None,
        idempotency_key: Optional[str] = None,
        delay_seconds: Optional[int] = None,
    ) -> ToolResult:
        """Persist a one-shot deadline in UTC and execute it at most once.

        Give the deadline exactly one way. ``run_at`` is an absolute
        ISO-8601 timestamp that must include an offset (for example
        ``2026-07-24T14:30:00+00:00``). ``delay_seconds`` is a relative
        "fire this long from now" and is resolved against the scheduler's
        own database clock, so it does not depend on the caller knowing the
        current time. The row is disabled and receives a terminal status
        after its claimed occurrence commits.

        To schedule your own follow-up turn, use ``task_name="self_followup"``
        with the intention in ``args_json`` — for example
        ``{"intent": "check whether CI on PR 3096 went green, then merge"}``.
        That fires a real turn carrying the intention, and it is refused
        (never silently accepted) if it could not.

        SURFACE LIMITATION (#3112 P2). The ``!schedule deadline`` chat command
        binds arguments STRICTLY BY POSITION — ``parse_command_args`` does not
        read ``key=value`` pairs — and ``run_at`` is the first parameter. So
        ``!schedule deadline delay_seconds=1200 task_name=self_followup``
        does NOT work: the whole first token lands in ``run_at`` and fails
        ISO-8601 parsing. The relative-delay form is reachable PROGRAMMATICALLY
        ONLY (a tool call with named arguments). From the chat command, pass an
        absolute ``run_at`` positionally instead. This is stated rather than
        quietly omitted because a docstring that drops an unreachable
        affordance hides the defect instead of reporting it.
        """
        if not str(task_name).strip():
            return ToolResult.failed("task_name is required")
        has_run_at = bool(str(run_at).strip())
        if has_run_at and delay_seconds is not None:
            return ToolResult.failed(
                "give either run_at or delay_seconds, not both"
            )
        if not has_run_at and delay_seconds is None:
            return ToolResult.failed(
                "one-shot schedules need run_at (absolute) or delay_seconds "
                "(relative to now)"
            )

        if delay_seconds is not None:
            try:
                delay = int(delay_seconds)
            except (TypeError, ValueError):
                return ToolResult.failed("delay_seconds must be an integer")
            if delay < 1:
                return ToolResult.failed("delay_seconds must be >= 1")
            # Resolved inside the schedule transaction against database time
            # so an API replica's clock skew cannot move the deadline.
            return await self._create_schedule(
                task_name=task_name,
                args_json=args_json,
                cron_expression="",
                next_run_at=None,
                schedule_kind="one_shot",
                run_at=None,
                timezone_name="UTC",
                misfire_policy=misfire_policy,
                misfire_grace_seconds=misfire_grace_seconds,
                idempotency_key=idempotency_key,
                delay_seconds=delay,
            )

        try:
            deadline = datetime.fromisoformat(run_at)
        except (TypeError, ValueError):
            return ToolResult.failed("run_at must be an ISO-8601 timestamp with an offset")
        if deadline.tzinfo is None:
            return ToolResult.failed("run_at must include a UTC offset or Z")
        deadline_utc = deadline.astimezone(timezone.utc).isoformat()
        return await self._create_schedule(
            task_name=task_name,
            args_json=args_json,
            cron_expression="",
            next_run_at=deadline_utc,
            schedule_kind="one_shot",
            run_at=deadline_utc,
            timezone_name="UTC",
            misfire_policy=misfire_policy,
            misfire_grace_seconds=misfire_grace_seconds,
            idempotency_key=idempotency_key,
        )

    def _prepare_self_followup_args(
        self, parsed_args: Dict[str, Any], *, schedule_kind: str
    ) -> Any:
        """Validate and complete the args for an agent-authored follow-up turn.

        Returns the normalized args dict, or a failed :class:`ToolResult`
        describing exactly why the follow-up was refused. Every branch here is
        a refusal rather than a downgrade: accepting a self-schedule that
        cannot produce a turn — or that produces one nobody can see — is the
        silent no-op #3101 exists to prevent.
        """
        from kestrel_sdk.signals import SignalMode
        from kestrel_sovereign.signals.context import get_current_signal
        from kestrel_sovereign.signals.sources.scheduler import cron_source_name
        from kestrel_sovereign.signals.sources.self_followup import (
            ALLOWED_PAYLOAD_KEYS,
            SelfFollowupIntentError,
            normalize_intent,
        )

        source_name = cron_source_name(SELF_FOLLOWUP_TASK_NAME)

        # 0. Volatile privacy modes forbid durable user content. The intent is
        #    free-form agent text derived from the conversation, and it is
        #    written to scheduled_tasks.args_json through the RAW persistent
        #    database -- the signal-log redactor does not reach that column.
        #    EPHEMERAL / ISOLATED / DEIDENTIFIED all promise that conversation
        #    content does not outlive the session, so persisting an intention
        #    here breaks the promise the mode makes. Refuse rather than write
        #    it and hope (#3112 gate-3 P1).
        from kestrel_sovereign.features.storage_access import (
            hides_persisted_user_content,
        )

        if hides_persisted_user_content(self.agent):
            return ToolResult.failed(
                "Cannot schedule a follow-up in a volatile privacy mode: the "
                "intent is conversation-derived text and would be written "
                "durably to scheduled_tasks.args_json, which this mode "
                "forbids. Report what remains in this turn instead.",
                data={
                    "success": False,
                    "task_name": SELF_FOLLOWUP_TASK_NAME,
                    "refused": "volatile_privacy_mode",
                },
            )

        # 1. One shot only. A recurring self-followup is an unbounded standing
        #    order to spend on turns; the agent asked for a single deferred
        #    intention, so make it say so.
        if schedule_kind != "one_shot":
            return ToolResult.failed(
                f"'{SELF_FOLLOWUP_TASK_NAME}' is one-shot only. Use "
                "schedule_add_deadline (run_at or delay_seconds), not a cron "
                "expression: a recurring self-followup would re-run the same "
                "intention forever.",
                data={"success": False, "task_name": SELF_FOLLOWUP_TASK_NAME},
            )

        # 2. Single hop. A persisted row starts a fresh causation chain, so the
        #    registry's allow_self_loops=False cannot see this; refuse here or
        #    a follow-up could queue a follow-up without bound (#3101 Q3).
        #    The live source alone is not enough: a follow-up that starts a
        #    causally linked turn (send an A2A task; the a2a.task_complete
        #    wake arrives later) produces a turn whose CURRENT source differs
        #    but whose causation_chain still carries cron.self_followup. A
        #    bare equality test permits that descendant to queue another
        #    follow-up, and _dispatch_scheduled_task builds the next signal
        #    with a FRESH chain, so the dispatcher's allow_self_loops=False
        #    cycle check cannot see the ancestry either. Walk the ancestor
        #    frames as well: self_followup -> A2A completion -> self_followup
        #    is the advertised bound being evaded one hop out of sight
        #    (#3112 gate-3 P1).
        current = get_current_signal()
        chain_sources = {
            getattr(frame, "source", "")
            for frame in getattr(current, "causation_chain", ()) or ()
        }
        live_source = getattr(current, "source", "") if current is not None else ""
        if current is not None and (
            live_source == source_name or source_name in chain_sources
        ):
            via_ancestor = live_source != source_name
            return ToolResult.failed(
                "A follow-up turn may not schedule another follow-up "
                "(single-hop bound)"
                + (
                    f" -- this turn descends from '{source_name}' via "
                    f"'{live_source}', so the chain is already one hop deep."
                    if via_ancestor
                    else "."
                )
                + " Do what you can in this turn and report what remains, so "
                "the next chat turn can queue it.",
                data={
                    "success": False,
                    "task_name": SELF_FOLLOWUP_TASK_NAME,
                    "refused": (
                        "self_followup_chain_ancestor"
                        if via_ancestor
                        else "self_followup_chain"
                    ),
                    "live_source": live_source,
                },
            )

        # 2b. In-turn origin required. ``SourceRegistration`` carries ONE
        #    static ``trust`` for the whole source — it cannot vary per
        #    payload — and this source declares ``Trust.TRUSTED`` on the
        #    stated ground that "the intention is authored by this agent
        #    inside its own turn". Nothing enforced that. A call arriving with
        #    neither a waking signal nor a live turn session has no
        #    agent-authored provenance, so accepting it would let a caller
        #    hand us an intention that later wakes a full cognition turn at
        #    TRUSTED. Refuse: caller-authored intent is a different feature
        #    with a strictly larger blast radius, and refusing it costs
        #    nothing anyone asked for.
        #    Asks ownership of the LIVE turn, not for a session id: a live
        #    turn with no chat session is still agent-authored, and
        #    ``_turn_session_id()`` answers None for it exactly as it does
        #    for a caller with no turn — the same absence-means-two-things
        #    conflation this branch exists to refuse.
        #    Unconditional on purpose (#3112 gate-2 P1): the earlier form was
        #    ``current is None and not self._owns_live_turn()``, which made
        #    provenance UNREACHABLE whenever any signal was in context.
        #    ``SignalDispatcher`` sets the current-signal ContextVar for
        #    ACTION and ARTIFACT handlers too, and a detached task keeps a
        #    COPIED value after dispatch — so a stale callback outside any
        #    live turn satisfied ``current is not None`` and skipped the
        #    check entirely. Presence of a signal is not authorship. The two
        #    questions were sharing one test: ``current`` answers "what woke
        #    us, and does that make this a second hop?", ``_owns_live_turn()``
        #    answers "is this agent-authored, in-turn work?".
        if not self._owns_live_turn():
            return ToolResult.failed(
                f"'{SELF_FOLLOWUP_TASK_NAME}' carries THIS agent's own "
                "intention across its own turn boundary, so it may only be "
                "scheduled from inside a live turn. This call does not own a "
                "live turn, so its intent is not agent-authored and the "
                "source's TRUSTED registration would be a lie about it. "
                "A signal in context is not authorship: ACTION and ARTIFACT "
                "handlers and detached tasks carry one too.",
                data={
                    "success": False,
                    "task_name": SELF_FOLLOWUP_TASK_NAME,
                    "refused": "no_in_turn_origin",
                },
            )

        # 3. The intention itself. An empty intent would fire a turn with
        #    nothing to act on, and an unknown key would only be rejected
        #    later by the source schema — after the row looked accepted.
        # `origin_session_id` gets its own refusal below; every other
        # non-`intent` key in the payload contract is scheduler-owned and
        # would be silently overwritten here.
        unexpected = sorted(
            set(parsed_args) - {"intent", "origin_session_id"}
        )
        if unexpected:
            return ToolResult.failed(
                f"'{SELF_FOLLOWUP_TASK_NAME}' args_json takes only \"intent\"; "
                f"unexpected keys: {unexpected}. The scheduler fills the rest "
                f"of the payload ({sorted(ALLOWED_PAYLOAD_KEYS)}).",
                data={"success": False, "task_name": SELF_FOLLOWUP_TASK_NAME},
            )
        if "intent" not in parsed_args:
            return ToolResult.failed(
                f"'{SELF_FOLLOWUP_TASK_NAME}' needs args_json with an "
                '"intent" describing the follow-up work, e.g. '
                '{"intent": "check CI on PR 3096, merge if green"}.',
                data={"success": False, "task_name": SELF_FOLLOWUP_TASK_NAME},
            )
        try:
            intent = normalize_intent(parsed_args["intent"])
        except SelfFollowupIntentError as error:
            return ToolResult.failed(
                f"Invalid self_followup intent: {error}",
                data={"success": False, "task_name": SELF_FOLLOWUP_TASK_NAME},
            )

        # 4. The session is resolved locally from the live turn, never taken
        #    from the caller's args (SIGNAL_SOURCES_GUIDE rule 2). Refuse a
        #    supplied value rather than overwriting it silently, so an attempt
        #    to aim a wake at another window is visible.
        if "origin_session_id" in parsed_args:
            return ToolResult.failed(
                "origin_session_id is resolved from the live turn and must "
                "not be supplied in args_json.",
                data={"success": False, "task_name": SELF_FOLLOWUP_TASK_NAME},
            )
        origin_session_id = self._turn_session_id() or ""

        # 5. The source must actually be able to run the turn. A missing
        #    registration, a non-COGNITION contract, or a missing prompt
        #    template all mean the row would come due and produce nothing.
        registry = getattr(self.agent, "signal_registry", None)
        registration = (
            registry.get(source_name) if registry is not None else None
        )
        if registration is None:
            return ToolResult.failed(
                f"The '{source_name}' signal source is not registered, so this "
                "schedule could not fire a turn. Refusing rather than "
                "persisting a row that would silently do nothing.",
                data={
                    "success": False,
                    "task_name": SELF_FOLLOWUP_TASK_NAME,
                    "refused": "source_not_registered",
                },
            )
        if SignalMode.COGNITION not in registration.allowed_modes:
            return ToolResult.failed(
                f"The '{source_name}' source does not allow COGNITION, so this "
                "schedule could not fire a turn.",
                data={
                    "success": False,
                    "task_name": SELF_FOLLOWUP_TASK_NAME,
                    "refused": "source_not_cognition",
                },
            )
        if registration.prompt_template is None:
            return ToolResult.failed(
                f"The '{source_name}' source has no prompt template, so the "
                "intention would never reach a turn.",
                data={
                    "success": False,
                    "task_name": SELF_FOLLOWUP_TASK_NAME,
                    "refused": "source_has_no_prompt_template",
                },
            )
        # 6. A session-bound wake needs BOTH session_id and a result_summary
        #    to render; with only the former it lands in the transcript and the
        #    open pane stays blank (#2877/#2922). Fail loudly at schedule time
        #    rather than firing into a window that shows nothing.
        if origin_session_id and registration.result_summary is None:
            return ToolResult.failed(
                f"The '{source_name}' source registers no result_summary, so a "
                "session-bound follow-up could not surface in this chat "
                "window. Refusing rather than firing into a blank pane.",
                data={
                    "success": False,
                    "task_name": SELF_FOLLOWUP_TASK_NAME,
                    "refused": "bound_wake_cannot_surface",
                },
            )
        # 7. A COGNITION-shaped registration is not necessarily THIS one. The
        #    scheduler registers its sources OPTIONAL, so a feature that took
        #    the name first with a different contract keeps it and the
        #    scheduler's is only reported as a MISMATCH. Steps 5-6 accept that
        #    incumbent, and the row would come due through its schema, prompt,
        #    trust and pre-turn guard instead of this source's (#3131).
        if not self._is_scheduler_cron_contract(
            SELF_FOLLOWUP_TASK_NAME, registration
        ):
            held_by = self._describe_source_holders(source_name)
            return ToolResult.failed(
                f"The '{source_name}' signal source is held by {held_by} with "
                "a contract this scheduler did not register (prompt template "
                f"{registration.prompt_template}). This follow-up would run "
                "through that contract's schema, prompt and trust policy, not "
                "its own, so it is refused rather than persisted.",
                data={
                    "success": False,
                    "task_name": SELF_FOLLOWUP_TASK_NAME,
                    "refused": "foreign_source_contract",
                    "held_by": held_by,
                },
            )

        return {
            "intent": intent,
            "origin_session_id": origin_session_id,
            "scheduled_at": datetime.now(timezone.utc).isoformat(),
        }

    def _is_scheduler_cron_contract(
        self, task_name: str, registration: Any
    ) -> bool:
        """Is *registration* the contract this scheduler registers for *task_name*?

        Only COGNITION cron tasks are asked: their registration is built for the
        agent alone, so it compares equal across scheduler reloads, whereas an
        ACTION or ARTIFACT handler captures this feature instance. Compared with
        :meth:`SourceRegistry.contract_equivalent`, the same structural test
        that reported the incumbent as a MISMATCH, so a field added to the
        contract is covered without being listed here (#3131).
        """
        from kestrel_sovereign.signals import SourceRegistry
        from kestrel_sovereign.signals.sources.scheduler import (
            COGNITION_CRON_REGISTRATION_BUILDERS,
        )

        expected = COGNITION_CRON_REGISTRATION_BUILDERS[task_name](self.agent)
        return SourceRegistry.contract_equivalent(registration, expected)

    def _describe_source_holders(self, source_name: str) -> str:
        """Name who holds *source_name* in the agent's signal registry."""
        registry = getattr(self.agent, "signal_registry", None)
        owners_of = getattr(registry, "owners_of", None)
        if not callable(owners_of):
            return "a holder this registry does not record"
        owners = owners_of(source_name)
        if not owners:
            # Only a host claim: ``owners_of`` lists feature holders.
            return "the host"
        return ", ".join(
            getattr(owner, "name", None) or type(owner).__name__
            for owner in owners
        )

    async def _create_schedule(self, **kwargs: Any) -> ToolResult:
        """Persist a schedule, serialised against privacy transitions.

        A ``self_followup`` row carries conversation-derived text, and
        ``_prepare_self_followup_args`` refuses to build one under a volatile
        privacy mode. That check is synchronous and returns; the INSERT happens
        several awaits later (``_scheduled_task_denied``,
        ``_lock_active_scheduler_rollout``, ``scheduler_database_clock``). The
        scheduler feature referenced ``privacy_transition_lock`` nowhere, so a
        transition to EPHEMERAL / ISOLATED / DEIDENTIFIED could land in that
        gap and the intent would reach raw ``args_json`` after the mode that
        forbids it was already active (#3112 gate-5 P1).

        Holding the agent's own transition lock across check-and-persist is
        what makes the check mean anything at the moment of the write. Taken
        only for the follow-up path: every other schedule kind carries tool
        arguments, not conversation content, and does not need to contend for
        a lock a privacy transition also wants.
        """
        if kwargs.get("task_name") == SELF_FOLLOWUP_TASK_NAME:
            lock_getter = getattr(self.agent, "_get_privacy_transition_lock", None)
            if callable(lock_getter):
                async with lock_getter():
                    return await self._create_schedule_locked(**kwargs)
        return await self._create_schedule_locked(**kwargs)

    async def _create_schedule_locked(
        self,
        *,
        task_name: str,
        args_json: str,
        cron_expression: str,
        next_run_at: Optional[str],
        schedule_kind: str,
        run_at: Optional[str],
        timezone_name: str,
        misfire_policy: str,
        misfire_grace_seconds: Optional[int],
        idempotency_key: Optional[str],
        delay_seconds: Optional[int] = None,
    ) -> ToolResult:
        """Validate shared schedule fields and atomically persist a row."""
        if not self._db:
            return ToolResult.failed("Database not available")
        try:
            parsed_args = json.loads(args_json)
        except json.JSONDecodeError as e:
            return ToolResult.failed(f"Invalid args_json: {e}")
        if not isinstance(parsed_args, dict):
            return ToolResult.failed("args_json must be a JSON object")
        if task_name == SELF_FOLLOWUP_TASK_NAME:
            prepared = self._prepare_self_followup_args(
                parsed_args, schedule_kind=schedule_kind
            )
            if isinstance(prepared, ToolResult):
                return prepared
            parsed_args = prepared
            args_json = json.dumps(parsed_args)
        if misfire_policy not in {"skip", "fire_once", "catch_up"}:
            return ToolResult.failed(
                "misfire_policy must be one of: skip, fire_once, catch_up"
            )
        if misfire_grace_seconds is not None:
            try:
                misfire_grace_seconds = int(misfire_grace_seconds)
            except (TypeError, ValueError):
                return ToolResult.failed("misfire_grace_seconds must be an integer")
            if misfire_grace_seconds < 0:
                return ToolResult.failed("misfire_grace_seconds must be >= 0")
        if idempotency_key is not None and not str(idempotency_key).strip():
            return ToolResult.failed("idempotency_key must not be empty")

        # A schedule whose target is itself a schedule-mutating tool is a
        # wrapper that launders both self_followup bounds: the wrapper row is
        # recurring while the inner row it creates is one-shot, and when the
        # wrapper fires there is no ``cron.self_followup`` signal in context,
        # so the single-hop check in _prepare_self_followup_args sees nothing
        # to refuse.  Both guards key on the name of the row being created,
        # and a rule keyed on a name is a rule a new name walks past.
        #
        # Derived, not enumerated: the refused set is every tool this feature
        # declares MINUS an explicit read-only allowlist.  A scheduler tool
        # added later is refused by default and its author must consciously
        # mark it read-only, rather than silently joining the schedulable set.
        mutating = self._schedule_mutating_tool_names()
        if task_name in mutating:
            return ToolResult.failed(
                f"'{task_name}' mutates schedules and cannot itself be a "
                f"scheduled task. A schedule whose target creates schedules "
                f"bypasses the self_followup one-shot and single-hop bounds. "
                f"Schedule the intended task directly.",
                data={
                    "success": False,
                    "task_name": task_name,
                    "refused": "schedule_mutating_target",
                    "schedule_mutating_tools": sorted(mutating),
                },
            )

        valid_names = self._scheduler_executable_task_names()
        if task_name not in valid_names:
            return ToolResult.failed(
                f"Unknown scheduled task '{task_name}'. It is not a registered "
                f"scheduler-executable task. Valid task names: {', '.join(sorted(valid_names))}.",
                data={"success": False, "task_name": task_name, "valid_task_names": sorted(valid_names)},
            )
        if await self._scheduled_task_denied(task_name):
            return ToolResult.failed(
                f"Scheduled task '{task_name}' is DENY-listed by security policy and cannot be scheduled.",
                data={"success": False, "task_name": task_name, "denied_by_policy": True},
            )

        task_id = str(uuid.uuid4())
        # Every persisted schedule has a base key, including legacy-style
        # callers that do not supply one.  The runner derives a deterministic
        # occurrence key from this base and exposes it to the target tool.
        base_idempotency = str(idempotency_key).strip() if idempotency_key else f"schedule:{task_id}"
        idempotency_error = validate_schedule_idempotency_base(base_idempotency)
        if idempotency_error is not None:
            return ToolResult.failed(f"idempotency_key {idempotency_error}")
        try:
            # Hold the same durable control row used by rollout activation.
            # ``EXISTS (state = active)`` alone is a snapshot check: a legacy
            # row can force active -> quiescing between that check and this
            # insert.  Updating the active control row inside the schedule
            # transaction serializes the writer with that transition on both
            # PostgreSQL and SQLite, so a newly runnable row is either fenced
            # by the transition or never inserted.
            async with self._schedule_transaction():
                if not await self._lock_active_scheduler_rollout():
                    return self._rollout_mutation_error()
                # The runner evaluates due work against database time. Read
                # that same clock while this schedule transaction owns its
                # rollout control row, so an API replica's skew cannot select
                # the wrong first cron occurrence across a minute boundary.
                schedule_now = await scheduler_database_clock(self._db)
                now_iso = schedule_now.isoformat()
                if schedule_kind == "cron":
                    try:
                        next_run_at = next_run(
                            cron_expression,
                            after=schedule_now,
                            timezone_name=timezone_name,
                        ).isoformat()
                    except CronParseError as e:
                        return ToolResult.failed(f"Cannot compute next run: {e}")
                elif delay_seconds is not None:
                    # "in 20 minutes" resolved against the same clock the
                    # runner selects due work with, not the caller's idea of
                    # now.
                    deadline_utc = (
                        schedule_now + timedelta(seconds=delay_seconds)
                    ).astimezone(timezone.utc).isoformat()
                    next_run_at = deadline_utc
                    run_at = deadline_utc
                inserted = await self._db.execute(
                    """
                    INSERT INTO scheduled_tasks
                        (id, agent_id, task_name, cron_expression, args_json, enabled,
                         last_run_at, next_run_at, created_at, schedule_kind, run_at,
                         timezone_name, misfire_policy, misfire_grace_seconds,
                         idempotency_key, attempt_count, scheduler_protocol_version,
                         scheduler_rollout_fenced, scheduler_claim_fenced,
                         scheduler_registration_nonce)
                    VALUES (?, ?, ?, ?, ?, 1, NULL, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 0, 0, ?)
                    """,
                    (
                        task_id, self._agent_id, task_name, cron_expression, args_json,
                        next_run_at, now_iso, schedule_kind, run_at, timezone_name,
                        misfire_policy, misfire_grace_seconds, base_idempotency,
                        SCHEDULER_PROTOCOL_VERSION,
                        self._pending_scheduler_registration_nonce(),
                    ),
                )
                if not self._scheduler_mutation_wrote(inserted):
                    # A real DB should never return zero after holding the
                    # control-row lock; fail closed instead of claiming a
                    # schedule exists when persistence did not happen.
                    return ToolResult.failed("Failed to persist scheduled task")
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("Failed to add scheduled task: %s", e)
            return ToolResult.failed(str(e))

        description = f"deadline={run_at}" if schedule_kind == "one_shot" else f"cron={cron_expression} timezone={timezone_name}"
        logger.info("Scheduled task added: %s (%s) %s next=%s", task_id, task_name, description, next_run_at)
        return ToolResult.ok(
            confirmation=f"Scheduled '{task_name}' (id={task_id[:8]}) {description} next={next_run_at}",
            data={
                "success": True, "task_id": task_id, "task_name": task_name,
                "cron_expression": cron_expression or None, "run_at": run_at,
                "schedule_kind": schedule_kind, "timezone": timezone_name,
                "misfire_policy": misfire_policy,
                "misfire_grace_seconds": misfire_grace_seconds,
                "idempotency_key": base_idempotency,
                "next_run_at": next_run_at, "created_at": now_iso,
                # The enqueue half of the enqueue/fire/miss record (#3101):
                # say plainly whether the follow-up turn will surface in a
                # chat window or run unattended, so a caller never has to
                # infer it from an empty field.
                **(
                    {
                        "self_followup": {
                            "session_bound": bool(
                                parsed_args.get("origin_session_id")
                            ),
                            # Routing INTENT at enqueue time. Nothing has been
                            # delivered yet — the wake has not fired — so this
                            # must not be phrased as "user_visible" (#3112 P2).
                            "delivery_intent": (
                                "session_bound"
                                if parsed_args.get("origin_session_id")
                                else "internal_unattended"
                            ),
                        }
                    }
                    if task_name == SELF_FOLLOWUP_TASK_NAME
                    else {}
                ),
            },
        )

    @tool(
        "schedule_remove",
        "Remove a scheduled task by ID",
        category=ToolCategory.UTILITY,
        command_prefix="!schedule remove",
    )
    async def schedule_remove(self, task_id: str) -> ToolResult:
        """
        Remove a scheduled task.

        Args:
            task_id: The UUID of the task to remove
        """
        if not self._db:
            return ToolResult.failed("Database not available")

        try:
            # Keep invalidating the claim and terminalizing its log in one
            # transaction. Mutate the schedule row first, matching runner
            # finalization and the pause/update paths, before acquiring the
            # execution-log row. A crash between those writes must not strand
            # an impossible-to-recover ``claimed`` record.
            async with self._schedule_transaction():
                if not await self._lock_scheduler_rollout_for_pause():
                    return self._rollout_mutation_error()
                if not await self._lock_mutable_scheduler_row(task_id):
                    return ToolResult.failed(
                        f"Task {task_id} not found",
                        data={"task_id": task_id},
                    )
                row = await self._db.fetchone(
                    "SELECT id FROM scheduled_tasks WHERE id = ? AND agent_id = ?",
                    (task_id, self._agent_id),
                )
                if not row:
                    return ToolResult.failed(
                        f"Task {task_id} not found",
                        data={"task_id": task_id},
                    )
                removed = await self._db.execute(
                    "DELETE FROM scheduled_tasks WHERE id = ? AND agent_id = ?",
                    (task_id, self._agent_id),
                )
                if not self._scheduler_mutation_wrote(removed):
                    return ToolResult.failed("Failed to remove scheduled task")
                await self._cancel_claimed_executions(
                    task_id, "schedule removed before outcome commit"
                )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("Failed to remove task %s: %s", task_id, e)
            return ToolResult.failed(str(e))

        logger.info("Scheduled task removed: %s", task_id)
        return ToolResult.ok(
            confirmation=f"Removed scheduled task {task_id}",
            data={"success": True, "task_id": task_id, "status": "removed"},
        )

    @tool(
        "schedule_pause",
        "Pause a scheduled task (stops it from running until resumed)",
        category=ToolCategory.UTILITY,
        command_prefix="!schedule pause",
    )
    async def schedule_pause(self, task_id: str) -> ToolResult:
        """
        Pause a scheduled task.

        Args:
            task_id: The UUID of the task to pause
        """
        if not self._db:
            return ToolResult.failed("Database not available")

        try:
            async with self._schedule_transaction():
                # Unlike create/resume/update, pausing is safe and necessary
                # during a quiescing rollout. Lock whichever v2 control state
                # currently owns the DID before deciding whether an enabled=0
                # row is an intentional pause or a rollout fence.
                if not await self._lock_scheduler_rollout_for_pause():
                    return self._rollout_mutation_error()
                # A legacy row may be paused only after this transaction has
                # locked the current quiescing control epoch and verified that
                # the row belongs to its exact rollout fence. It stays
                # otherwise immutable: remove/resume/update use the ordinary
                # v2-only target lock.
                if not await self._lock_mutable_scheduler_row(
                    task_id,
                    pause_legacy_rollout_nonce=(
                        await self._locked_quiescing_scheduler_rollout_nonce()
                    ),
                ):
                    return ToolResult.failed(
                        f"Task {task_id} not found",
                        data={"task_id": task_id},
                    )
                row = await self._db.fetchone(
                    """
                    SELECT id, enabled, scheduler_claim_fenced,
                           scheduler_rollout_fenced
                    FROM scheduled_tasks WHERE id = ? AND agent_id = ?
                    """,
                    (task_id, self._agent_id),
                )
                if not row:
                    return ToolResult.failed(
                        f"Task {task_id} not found",
                        data={"task_id": task_id},
                    )

                claim_fenced = bool(row[2]) if len(row) > 2 else False
                rollout_fenced = bool(row[3]) if len(row) > 3 else False
                unresolved = await self._has_unresolved_execution(task_id)
                if not row[1] and not claim_fenced and not rollout_fenced:
                    return ToolResult.ok(
                        confirmation=f"Task {task_id} was already paused (no-op)",
                        data={"success": True, "task_id": task_id, "status": "already_paused"},
                    )

                paused = await self._db.execute(
                    """
                    UPDATE scheduled_tasks
                    SET enabled = 0, lease_owner = NULL, lease_expires_at = NULL,
                        claim_token = NULL,
                        claim_execution_id = CASE WHEN ? = 1 THEN claim_execution_id ELSE NULL END,
                        claim_scheduled_for = CASE WHEN ? = 1 THEN claim_scheduled_for ELSE NULL END,
                        terminal_status = CASE WHEN ? = 1 THEN 'unresolved_effect' ELSE terminal_status END,
                        scheduler_claim_fenced = 0,
                        scheduler_rollout_fenced = 0,
                        scheduler_rollout_fenced_at = NULL
                    WHERE id = ? AND agent_id = ?
                    """,
                    (int(unresolved), int(unresolved), int(unresolved), task_id, self._agent_id),
                )
                if not self._scheduler_mutation_wrote(paused):
                    return ToolResult.failed("Failed to pause scheduled task")
                await self._cancel_claimed_executions(
                    task_id, "schedule paused before outcome commit"
                )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("Failed to pause task %s: %s", task_id, e)
            return ToolResult.failed(str(e))

        logger.info("Scheduled task paused: %s", task_id)
        return ToolResult.ok(
            confirmation=f"Paused scheduled task {task_id}",
            data={"success": True, "task_id": task_id, "status": "paused"},
        )

    @tool(
        "schedule_resume",
        "Resume a paused scheduled task",
        category=ToolCategory.UTILITY,
        command_prefix="!schedule resume",
    )
    async def schedule_resume(
        self,
        task_id: str,
        acknowledge_ambiguous_effect: bool = False,
    ) -> ToolResult:
        """
        Resume a paused scheduled task.

        Args:
            task_id: The UUID of the task to resume
            acknowledge_ambiguous_effect: Confirm that an operator reconciled
                the possible legacy effect before re-enabling an occurrence
                disabled during protocol rollout.
        """
        if not self._db:
            return ToolResult.failed("Database not available")

        try:
            # The state decision belongs under the active control-row lock.
            # Otherwise a concurrent pause can land between this read and the
            # resume write, and be silently undone by stale enabled=0 data.
            async with self._schedule_transaction():
                if not await self._lock_active_scheduler_rollout():
                    return self._rollout_mutation_error()
                if not await self._lock_mutable_scheduler_row(task_id):
                    return ToolResult.failed(
                        f"Task {task_id} not found",
                        data={"task_id": task_id},
                    )
                row = await self._db.fetchone(
                    """
                    SELECT id, enabled, cron_expression, schedule_kind, run_at,
                           timezone_name, terminal_status, scheduler_claim_fenced,
                           scheduler_rollout_fenced
                    FROM scheduled_tasks WHERE id = ? AND agent_id = ?
                    """,
                    (task_id, self._agent_id),
                )
                if not row:
                    return ToolResult.failed(
                        f"Task {task_id} not found",
                        data={"task_id": task_id},
                    )

                claim_fenced = bool(row[7]) if len(row) > 7 else False
                rollout_fenced = bool(row[8]) if len(row) > 8 else False
                if rollout_fenced:
                    return self._rollout_mutation_error()
                if row[1] or claim_fenced:
                    return ToolResult.ok(
                        confirmation=f"Task {task_id} was already running (no-op)",
                        data={"success": True, "task_id": task_id, "status": "already_running"},
                    )

                cron_expr = row[2]
                schedule_kind = row[3] if len(row) > 3 and row[3] else "cron"
                run_at = row[4] if len(row) > 4 else None
                timezone_name = row[5] if len(row) > 5 and row[5] else "UTC"
                terminal_status = row[6] if len(row) > 6 else None
                if terminal_status == "unresolved_effect" or await self._has_unresolved_execution(task_id):
                    return ToolResult.failed(
                        f"Task {task_id} has an unresolved dispatched effect; reconcile its execution log before resuming",
                        data={"task_id": task_id, "disabled_reason": "unresolved_effect", "recoverable": False},
                    )
                if terminal_status == "invalid_idempotency_key":
                    return ToolResult.failed(
                        f"Task {task_id} has an invalid persisted idempotency key; "
                        "repair or recreate the schedule before enabling it",
                        data={
                            "task_id": task_id,
                            "disabled_reason": terminal_status,
                            "recovery_action": (
                                "repair or recreate the schedule with a valid "
                                "idempotency key"
                            ),
                        },
                    )
                if (
                    schedule_kind == "one_shot"
                    and terminal_status == "execution_log_inconsistent"
                ):
                    return ToolResult.failed(
                        f"Task {task_id} has inconsistent execution history for "
                        "its one-shot occurrence; reconcile the execution log "
                        "and recreate the deadline instead of replaying it",
                        data={
                            "task_id": task_id,
                            "disabled_reason": terminal_status,
                            "recoverable": False,
                            "recovery_action": (
                                "reconcile the execution log and recreate the "
                                "one-shot schedule"
                            ),
                        },
                    )
                if (
                    terminal_status == ROLLOUT_AMBIGUOUS_LEGACY_OCCURRENCE
                    and not acknowledge_ambiguous_effect
                ):
                    return ToolResult.failed(
                        f"Task {task_id} may already have run under the legacy "
                        "scheduler; reconcile its external effect, then retry "
                        "with acknowledge_ambiguous_effect=true",
                        data={
                            "task_id": task_id,
                            "disabled_reason": terminal_status,
                            "recoverable": True,
                            "recovery_action": (
                                "verify the legacy occurrence's effect and retry "
                                "schedule_resume with "
                                "acknowledge_ambiguous_effect=true"
                            ),
                        },
                    )
                from kestrel_sovereign.features.scheduler.status import (
                    SCHEDULER_SAFETY_DISABLEMENT_REASONS,
                )

                if (
                    schedule_kind == "one_shot"
                    and terminal_status
                    and terminal_status not in SCHEDULER_SAFETY_DISABLEMENT_REASONS
                ):
                    return ToolResult.failed(
                        f"Task {task_id} is a terminal one-shot deadline "
                        f"({terminal_status}) and cannot be resumed"
                    )
                cron_now_invalid = False
                if schedule_kind == "one_shot":
                    next_run_at = run_at
                    if not next_run_at:
                        return ToolResult.failed(f"One-shot task {task_id} has no run_at deadline")
                else:
                    try:
                        schedule_now = await scheduler_database_clock(self._db)
                        nxt = next_run(
                            cron_expr,
                            after=schedule_now,
                            timezone_name=timezone_name,
                        )
                        next_run_at = nxt.isoformat()
                    except CronParseError:
                        next_run_at = None
                        cron_now_invalid = True

                # The pause's cause goes with the pause (#3873).
                clear_cause = ", ".join(
                    f"{column} = NULL" for column in PAUSE_CAUSE_COLUMNS
                )
                resumed = await self._db.execute(
                    f"""
                    UPDATE scheduled_tasks
                    SET enabled = 1, next_run_at = ?, terminal_status = NULL,
                        {clear_cause},
                        terminal_at = NULL, lease_owner = NULL, lease_expires_at = NULL,
                        claim_token = NULL, claim_execution_id = NULL,
                        claim_scheduled_for = NULL, scheduler_claim_fenced = 0,
                        scheduler_rollout_fenced = 0,
                        scheduler_rollout_fenced_at = NULL,
                        scheduler_protocol_version = ?
                    WHERE id = ? AND agent_id = ?
                    """,
                    (
                        next_run_at, SCHEDULER_PROTOCOL_VERSION, task_id,
                        self._agent_id,
                    ),
                )
                if not self._scheduler_mutation_wrote(resumed):
                    return ToolResult.failed("Failed to resume scheduled task")
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("Failed to resume task %s: %s", task_id, e)
            return ToolResult.failed(str(e))

        logger.info("Scheduled task resumed: %s (next_run=%s)", task_id, next_run_at)
        data = {
            "success": True,
            "task_id": task_id,
            "status": "resumed",
            "next_run_at": next_run_at,
            "recovered_from": terminal_status,
        }

        if terminal_status == ROLLOUT_AMBIGUOUS_LEGACY_OCCURRENCE:
            data["recovery"] = (
                "operator explicitly re-enabled an occurrence disabled during "
                "legacy rollout ambiguity"
            )

        # Honesty: a resumed task whose cron expression no longer parses
        # is enabled in the DB but has next_run_at=None — the runner will
        # never fire it. The agent must speak that the task won't actually
        # run, not just claim it was resumed.
        if cron_now_invalid:
            return ToolResult.partial(
                confirmation=f"Resumed task {task_id} (enabled flag set)",
                error=(
                    f"cron expression {cron_expr!r} no longer parses; "
                    "next_run_at is null and the runner will never fire "
                    "this task. Use schedule_update to set a valid cron."
                ),
                data=data,
            )

        return ToolResult.ok(
            confirmation=f"Resumed scheduled task {task_id} (next={next_run_at})",
            data=data,
        )

    @tool(
        "schedule_update",
        "Update the cron expression of an existing scheduled task",
        category=ToolCategory.UTILITY,
        command_prefix="!schedule update",
    )
    async def schedule_update(
        self,
        task_id: str,
        cron_expression: str,
        timezone_name: Optional[str] = None,
    ) -> ToolResult:
        """
        Update the cron expression on an existing scheduled task and recompute
        its next_run_at. Used by dynamic/self-adjusting schedulers (e.g. the
        reflection loop) to change task cadence without removing and re-adding.

        Args:
            task_id: The UUID of the task to update
            cron_expression: New cron expression (5 fields or alias)
            timezone_name: Optional replacement IANA timezone.  Omit to retain
                the schedule's existing zone.
        """
        if not self._db:
            return ToolResult.failed("Database not available")

        try:
            parse(cron_expression)
            if timezone_name is not None:
                get_timezone(timezone_name)
        except CronParseError as e:
            return ToolResult.failed(f"Invalid cron expression: {e}")

        try:
            # Read the row only after the same control-row lock that guards
            # the write. Reading enabled outside this transaction let a
            # concurrent pause/resume be overwritten by a stale update.
            async with self._schedule_transaction():
                if not await self._lock_active_scheduler_rollout():
                    return self._rollout_mutation_error()
                if not await self._lock_mutable_scheduler_row(task_id):
                    return ToolResult.failed(
                        f"Task {task_id} not found",
                        data={"task_id": task_id},
                    )
                row = await self._db.fetchone(
                    """
                    SELECT cron_expression, enabled, schedule_kind, timezone_name,
                           scheduler_claim_fenced, scheduler_rollout_fenced
                    FROM scheduled_tasks WHERE id = ? AND agent_id = ?
                    """,
                    (task_id, self._agent_id),
                )
                if not row:
                    return ToolResult.failed(
                        f"Task {task_id} not found",
                        data={"task_id": task_id},
                    )

                old_cron = row[0]
                if await self._has_unresolved_execution(task_id):
                    return ToolResult.failed(
                        f"Task {task_id} has an unresolved dispatched effect; reconcile it before changing its occurrence",
                        data={"task_id": task_id, "disabled_reason": "unresolved_effect"},
                    )
                claim_fenced = bool(row[4]) if len(row) > 4 else False
                rollout_fenced = bool(row[5]) if len(row) > 5 else False
                if rollout_fenced:
                    # An active control row plus a fenced row is corrupt or a
                    # concurrent transition; never clear its safety fence from
                    # a stale definition update.
                    return self._rollout_mutation_error()
                enabled = bool(row[1]) or claim_fenced
                schedule_kind = row[2] if len(row) > 2 and row[2] else "cron"
                current_timezone = row[3] if len(row) > 3 and row[3] else "UTC"
                if schedule_kind != "cron":
                    return ToolResult.failed(
                        "One-shot deadlines do not have a cron expression to update"
                    )
                effective_timezone = timezone_name or current_timezone

                if old_cron == cron_expression and effective_timezone == current_timezone:
                    return ToolResult.ok(
                        confirmation=(
                            f"Task {task_id} cron unchanged ({cron_expression}); no-op"
                        ),
                        data={
                            "success": True,
                            "task_id": task_id,
                            "status": "unchanged",
                            "cron_expression": cron_expression,
                        },
                    )

                next_run_at: Optional[str] = None
                if enabled:
                    try:
                        schedule_now = await scheduler_database_clock(self._db)
                        next_run_at = next_run(
                            cron_expression,
                            after=schedule_now,
                            timezone_name=effective_timezone,
                        ).isoformat()
                    except CronParseError as e:
                        return ToolResult.failed(f"Cannot compute next run: {e}")

                updated = await self._db.execute(
                    """
                    UPDATE scheduled_tasks
                    SET cron_expression = ?, timezone_name = ?, next_run_at = ?,
                        enabled = ?, scheduler_protocol_version = ?,
                        lease_owner = NULL, lease_expires_at = NULL,
                        claim_token = NULL, claim_execution_id = NULL,
                        claim_scheduled_for = NULL, scheduler_claim_fenced = 0,
                        scheduler_rollout_fenced = 0,
                        scheduler_rollout_fenced_at = NULL
                    WHERE id = ? AND agent_id = ?
                    """,
                    (
                        cron_expression, effective_timezone, next_run_at,
                        1 if enabled else 0, SCHEDULER_PROTOCOL_VERSION,
                        task_id, self._agent_id,
                    ),
                )
                if not self._scheduler_mutation_wrote(updated):
                    return ToolResult.failed("Failed to update scheduled task")
                await self._cancel_claimed_executions(
                    task_id,
                    "schedule definition updated before outcome commit",
                    status="superseded",
                )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("Failed to update task %s: %s", task_id, e)
            return ToolResult.failed(str(e))

        logger.info(
            "Scheduled task updated: %s cron: %s -> %s (next=%s)",
            task_id, old_cron, cron_expression, next_run_at,
        )
        return ToolResult.ok(
            confirmation=(
                f"Updated task {task_id} cron: {old_cron} -> {cron_expression} "
                f"(next={next_run_at})"
            ),
            data={
                "success": True,
                "task_id": task_id,
                "status": "updated",
                "old_cron": old_cron,
                "cron_expression": cron_expression,
                "timezone": effective_timezone,
                "next_run_at": next_run_at,
            },
        )

    async def _has_unresolved_execution(self, task_id: str) -> bool:
        if self._database_backend_type() not in {"postgres", "sqlite"}:
            return False
        return bool(await self._db.fetchone(
            "SELECT id FROM task_execution_log WHERE task_id = ? AND agent_id = ? AND status = 'executing' LIMIT 1",
            (task_id, self._agent_id),
        ))

    async def _cancel_claimed_executions(
        self,
        task_id: str,
        reason: str,
        *,
        status: str = "cancelled",
    ) -> None:
        """Terminalize claims invalidated by an operator schedule mutation.

        The scheduler runner still owns the CAS against its lease token.  This
        helper only closes logs after the mutation has cleared that token, so
        a stale worker cannot later overwrite the operator's intent.
        """
        if self._database_backend_type() in {"postgres", "sqlite"}:
            # The caller already owns the schedule transaction. Evaluate the
            # completion timestamp in the terminal UPDATE itself, matching
            # runner finalization so a blocked/clock-skewed API replica cannot
            # write an audit time that precedes its durable mutation.
            completed_at_sql = scheduler_database_now_sql(self._db)
            await self._db.execute(
                f"""
                UPDATE task_execution_log
                SET status = ?, result_text = ?, completed_at = {completed_at_sql}
                WHERE task_id = ? AND agent_id = ? AND status = 'claimed'
                """,
                (status, reason, task_id, self._agent_id),
            )
            return

        # Preserve the historic lightweight-adapter contract where there is
        # no durable database clock to query or express in SQL.
        await self._db.execute(
            """
            UPDATE task_execution_log
            SET status = ?, result_text = ?, completed_at = ?
            WHERE task_id = ? AND agent_id = ? AND status = 'claimed'
            """,
            (status, reason, datetime.now(timezone.utc).isoformat(), task_id, self._agent_id),
        )

    @asynccontextmanager
    async def _schedule_transaction(self):
        """Use a DB transaction while retaining lightweight legacy test DBs."""
        transaction = getattr(self._db, "transaction", None)
        if not callable(transaction):
            yield
            return
        context = transaction()
        if not hasattr(context, "__aenter__"):
            yield
            return
        async with context:
            yield

    def _database_backend_type(self) -> str:
        """Return the concrete scheduler database type."""

        backend_type = getattr(self._db, "backend_type", "")
        return backend_type.lower() if isinstance(backend_type, str) else ""

    async def _lock_mutable_scheduler_row(
        self,
        task_id: str,
        *,
        pause_legacy_rollout_nonce: Optional[str] = None,
    ) -> Optional[bool]:
        """Lock, version-check, and adopt a schedule before mutating it.

        Global and control-row compatibility alone is insufficient: a newer
        writer can create an individual future-version schedule after this
        feature starts.  Every API that changes that schedule must inspect its
        version under the same transaction before overwriting fences or claim
        state.  The locked row is also the authoritative place to adopt a
        foreign dynamic-registration marker.  ``schedule_pause`` alone may
        supply a locked quiescing activation nonce to turn a legacy row that
        is fenced by that exact epoch into an intentional durable pause.
        """

        backend_type = self._database_backend_type()
        if backend_type not in {"postgres", "sqlite"}:
            # Keep deliberately minimal legacy test adapters usable. Concrete
            # scheduler backends always take the durable path below.
            return True
        sql = """
            SELECT scheduler_protocol_version, scheduler_registration_nonce,
                   scheduler_rollout_fenced, scheduler_rollout_nonce
            FROM scheduled_tasks
            WHERE id = ? AND agent_id = ?
        """
        if backend_type == "postgres":
            sql += " FOR UPDATE"
        row = await self._db.fetchone(sql, (task_id, self._agent_id))
        if row is None:
            return None
        version = row[0] if row else None
        if version is None:
            protocol_version = None
        else:
            try:
                protocol_version = int(version)
            except (TypeError, ValueError):
                return False
        if (
            protocol_version is not None
            and protocol_version > SCHEDULER_PROTOCOL_VERSION
        ):
            raise SchedulerProtocolVersionIncompatible()
        if protocol_version != SCHEDULER_PROTOCOL_VERSION:
            # A NULL/older marker is evidence of a legacy writer. Do not
            # stamp it as v2 (or let removal erase it) before reconciliation
            # can fence that writer and require an explicit rollout ACK. The
            # sole exception is pause: after the control row and this target
            # have both been locked in this transaction, a current rollout
            # fence may be converted into an intentional durable pause. A
            # stale or absent nonce remains immutable.
            if (
                pause_legacy_rollout_nonce is not None
                and bool(row[2])
                and row[3] == pause_legacy_rollout_nonce
            ):
                return True
            return False
        return await adopt_scheduler_registration_ownership(
            self._db,
            task_id=task_id,
            agent_id=self._agent_id,
            observed_registration_nonce=row[1] if len(row) > 1 else None,
            pending_registration_nonce=self._pending_scheduler_registration_nonce(),
        )

    async def _locked_quiescing_scheduler_rollout_nonce(self) -> Optional[str]:
        """Return the locked quiescing epoch that can authorize legacy pause.

        :meth:`_lock_scheduler_rollout_for_pause` has already taken the
        control-row lock in the enclosing schedule transaction. Re-reading it
        with ``FOR UPDATE`` on PostgreSQL makes the dependency explicit at the
        point where the target-row lock is evaluated; SQLite's write
        transaction provides the corresponding serialization. Only a nonempty
        activation nonce from the current v2 quiescing control row can relax
        the legacy-row rejection for ``schedule_pause``.
        """

        backend_type = self._database_backend_type()
        if backend_type not in {"postgres", "sqlite"}:
            return None

        sql = """
            SELECT protocol_version, state, activation_nonce
            FROM scheduler_protocol_rollout
            WHERE agent_id = ?
        """
        if backend_type == "postgres":
            sql += " FOR UPDATE"
        row = await self._db.fetchone(sql, (self._agent_id,))
        if row is None or len(row) < 3:
            return None
        try:
            protocol_version = int(row[0])
        except (TypeError, ValueError):
            return None
        nonce = row[2]
        if (
            protocol_version == SCHEDULER_PROTOCOL_VERSION
            and row[1] == SCHEDULER_ROLLOUT_STATE_QUIESCING
            and isinstance(nonce, str)
            and nonce
        ):
            return nonce
        return None

    async def _lock_compatible_scheduler_protocol(
        self,
        *,
        allowed_states: set[str],
    ) -> bool:
        """Lock and validate global plus DID protocol state before mutation.

        PostgreSQL row locks linearize a live future-version transition with
        the schedule write. SQLite first executes a predicate-protected no-op
        write to acquire its transaction writer slot; a future global row
        matches nothing and is inspected without being changed. Callers must
        already own :meth:`_schedule_transaction`.
        """

        backend_type = self._database_backend_type()
        if backend_type not in {"postgres", "sqlite"}:
            # Retain the historical adapter contract for deliberately minimal
            # unit/integration doubles. Concrete persistent backends always
            # take the global+tenant compatibility path below.
            state_sql = ", ".join(
                f"'{state}'" for state in sorted(allowed_states)
            )
            locked = await self._db.execute(
                f"""
                UPDATE scheduler_protocol_rollout
                SET updated_at = updated_at
                WHERE agent_id = ? AND protocol_version = ?
                  AND state IN ({state_sql})
                """,
                (self._agent_id, SCHEDULER_PROTOCOL_VERSION),
            )
            return self._scheduler_mutation_wrote(locked)

        if backend_type == "postgres":
            schema_row = await self._db.fetchone(
                """
                SELECT protocol_version
                FROM scheduler_protocol_schema
                WHERE singleton = 1
                FOR UPDATE
                """
            )
        else:
            if backend_type == "sqlite":
                await self._db.execute(
                    """
                    UPDATE scheduler_protocol_schema
                    SET protocol_version = protocol_version
                    WHERE singleton = 1 AND protocol_version <= ?
                    """,
                    (SCHEDULER_PROTOCOL_VERSION,),
                )
            schema_row = await self._db.fetchone(
                """
                SELECT protocol_version
                FROM scheduler_protocol_schema
                WHERE singleton = 1
                """
            )

        if schema_row is None or not schema_row:
            return False
        try:
            schema_version = int(schema_row[0])
        except (TypeError, ValueError):
            return False
        if schema_version > SCHEDULER_PROTOCOL_VERSION:
            raise SchedulerProtocolVersionIncompatible()
        if schema_version != SCHEDULER_PROTOCOL_VERSION:
            return False

        rollout_sql = """
            SELECT protocol_version, state
            FROM scheduler_protocol_rollout
            WHERE agent_id = ?
        """
        if backend_type == "postgres":
            rollout_sql += " FOR UPDATE"
        rollout_row = await self._db.fetchone(
            rollout_sql,
            (self._agent_id,),
        )
        if rollout_row is None or len(rollout_row) < 2:
            return False
        try:
            rollout_version = int(rollout_row[0])
        except (TypeError, ValueError):
            return False
        if rollout_version > SCHEDULER_PROTOCOL_VERSION:
            raise SchedulerProtocolVersionIncompatible()
        compatible = (
            rollout_version == SCHEDULER_PROTOCOL_VERSION
            and rollout_row[1] in allowed_states
        )
        if not compatible:
            return False

        # A pending registration preserves its own ownership marker while it
        # seeds schedules. Any other feature instance that mutates this DID
        # adopts the control row instead, preventing the first registration's
        # rollback from deleting state a different replica now relies on.
        pending_nonce = self._pending_scheduler_registration_nonce()
        await self._db.execute(
            """
            UPDATE scheduler_protocol_rollout
            SET scheduler_registration_nonce = CASE
                WHEN scheduler_registration_nonce = ?
                THEN scheduler_registration_nonce
                ELSE NULL
            END
            WHERE agent_id = ? AND protocol_version = ?
              AND state IN ({states})
            """.format(states=", ".join("?" for _ in sorted(allowed_states))),
            (
                pending_nonce,
                self._agent_id,
                SCHEDULER_PROTOCOL_VERSION,
                *sorted(allowed_states),
            ),
        )
        return True

    async def _lock_active_scheduler_rollout(self) -> bool:
        """Lock this DID's active rollout epoch for a runnable mutation.

        The no-op assignment is intentional.  PostgreSQL takes a row lock,
        SQLite serializes the write transaction, and the predicate rejects a
        DID that is quiescing or has no v2 protocol control row.  This must be
        called *inside* :meth:`_schedule_transaction` before adding, resuming,
        or otherwise making a schedule runnable.
        """

        return await self._lock_compatible_scheduler_protocol(
            allowed_states={"active"},
        )

    async def _lock_scheduler_rollout_for_pause(self) -> bool:
        """Serialize a safe pause with active *or* quiescing rollout state.

        Pausing never makes work runnable, so it remains authorized during a
        rollout drain. The no-op control-row update makes activation wait for
        the pause's durable intent; clearing ``scheduler_rollout_fenced`` then
        prevents activation from restoring that row to enabled=1.
        """

        return await self._lock_compatible_scheduler_protocol(
            allowed_states={"active", "quiescing"},
        )

    @tool(
        "schedule_record_outcome",
        "Attach an engagement signal (0.0-1.0) to a past task execution",
        category=ToolCategory.UTILITY,
        command_prefix="!schedule outcome",
    )
    async def schedule_record_outcome(
        self,
        execution_id: str,
        signal: float,
    ) -> ToolResult:
        """
        Record an engagement signal on a past execution. Used when the
        downstream outcome is only known later — e.g. a morning_signal
        dispatched at 8am that the user replied to at 9:15am scores 1.0
        when the reply arrives.

        Signal is clamped to [0.0, 1.0].

        Args:
            execution_id: The id returned by schedule_history
            signal: Engagement score in [0.0, 1.0]
        """
        if not self._db:
            return ToolResult.failed("Database not available")

        try:
            signal_val = float(signal)
        except (TypeError, ValueError):
            return ToolResult.failed(f"signal must be numeric, got {signal!r}")

        clamped = max(0.0, min(1.0, signal_val))
        was_clamped = clamped != signal_val

        try:
            async with self._schedule_transaction():
                if not await self._lock_scheduler_rollout_for_pause():
                    return self._rollout_mutation_error()
                row = await self._db.fetchone(
                    """
                    SELECT id, status, task_id
                    FROM task_execution_log WHERE id = ? AND agent_id = ?
                    """,
                    (execution_id, self._agent_id),
                )
                if not row:
                    return ToolResult.failed(
                        f"Execution {execution_id} not found",
                        data={"execution_id": execution_id},
                    )
                if len(row) > 1 and row[1] == "claimed":
                    return ToolResult.failed(
                        "Cannot record an outcome for a claimed execution; "
                        "the scheduler still owns its finalization",
                        data={"execution_id": execution_id},
                    )
                # Retain historic outcome recording for a terminal log whose
                # schedule was intentionally removed, while protecting any
                # extant future-version task that owns this log.
                if len(row) > 2 and isinstance(row[2], str):
                    compatible = await self._lock_mutable_scheduler_row(row[2])
                    if compatible is False:
                        return ToolResult.failed(
                            f"Task {row[2]} not found",
                            data={"task_id": row[2]},
                        )

                updated = await self._db.execute(
                    """
                    UPDATE task_execution_log SET outcome_signal = ?
                    WHERE id = ? AND agent_id = ? AND status <> 'claimed'
                    """,
                    (clamped, execution_id, self._agent_id),
                )
                if not self._scheduler_mutation_wrote(updated):
                    return ToolResult.failed("Failed to record scheduler outcome")
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("Failed to record outcome for %s: %s", execution_id, e)
            return ToolResult.failed(str(e))

        data = {
            "success": True,
            "execution_id": execution_id,
            "signal": clamped,
            "signal_requested": signal_val,
            "signal_clamped": was_clamped,
        }

        # Honesty: silently clamping a 1.5 to 1.0 hides the over-range
        # input from the LLM. Surface as PARTIAL so the agent must
        # speak the clamping (same pattern as save_fact in #1091).
        if was_clamped:
            return ToolResult.partial(
                confirmation=(
                    f"Recorded outcome for {execution_id} "
                    f"(signal={clamped:.2f})"
                ),
                error=(
                    f"requested signal={signal_val} was outside [0.0, 1.0]; "
                    f"clamped to {clamped:.2f}"
                ),
                data=data,
            )
        return ToolResult.ok(
            confirmation=(
                f"Recorded outcome for {execution_id} (signal={clamped:.2f})"
            ),
            data=data,
        )

    @tool(
        "schedule_engagement",
        "Report aggregate engagement scores per scheduled task",
        category=ToolCategory.UTILITY,
        command_prefix="!schedule engagement",
    )
    async def schedule_engagement(self, days: int = 7) -> ToolResult:
        """
        Aggregate recent outcome signals per task.

        Returns one row per task with execution count, signal count (non-null),
        and mean signal over the window. A task with many executions but few
        signals indicates the downstream integration isn't reporting back —
        useful for diagnosing dead loops.

        Args:
            days: Look-back window in days (1-365, default: 7)
        """
        try:
            days = int(days)
        except (TypeError, ValueError):
            return ToolResult.failed(f"days must be an integer, got {days!r}")
        if days < 1 or days > 365:
            return ToolResult.failed("days must be in [1, 365]")

        if not self._db:
            return ToolResult.failed("Database not available")

        try:
            from datetime import timedelta
            since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
            rows = await self._db.fetchall(
                """
                SELECT
                    st.id, st.task_name, st.cron_expression,
                    COUNT(el.id) AS executions,
                    COUNT(el.outcome_signal) AS signals,
                    AVG(el.outcome_signal) AS mean_signal
                FROM scheduled_tasks st
                LEFT JOIN task_execution_log el
                    ON el.task_id = st.id AND el.executed_at >= ?
                WHERE st.agent_id = ?
                GROUP BY st.id, st.task_name, st.cron_expression
                ORDER BY st.task_name
                """,
                (since, self._agent_id),
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("Failed to aggregate engagement: %s", e)
            return ToolResult.failed(str(e))

        tasks = [
            {
                "task_id": row[0],
                "task_name": row[1],
                "cron_expression": row[2],
                "executions": row[3] or 0,
                "signals": row[4] or 0,
                "mean_signal": float(row[5]) if row[5] is not None else None,
            }
            for row in rows
        ]
        # Rated runs survive execution-log retention (#3785); unrated ones do
        # not, so a window longer than the retention undercounts executions.
        from kestrel_sovereign.storage.retention import load_telemetry_retention

        retained_days = load_telemetry_retention().days.get("task_execution_log")
        confirmation = f"Engagement over last {days} day(s): {len(tasks)} task(s)"
        if retained_days is not None and days > retained_days:
            confirmation += (
                f"; unrated runs older than {retained_days} days are pruned, "
                f"so execution counts cover the last {retained_days} days"
            )
        return ToolResult.ok(
            confirmation=confirmation,
            data={
                "window_days": days,
                "tasks": tasks,
                "count": len(tasks),
                "execution_log_retention_days": retained_days,
            },
        )

    @tool(
        "schedule_history",
        "Show recent task execution history",
        category=ToolCategory.UTILITY,
        command_prefix="!schedule history",
    )
    async def schedule_history(self, limit: int = 20) -> ToolResult:
        """
        Show recent task execution history.

        Args:
            limit: Maximum number of execution records to return (default: 20)
        """
        if not self._db:
            return ToolResult.failed("Database not available")

        try:
            rows = await self._db.fetchall(
                """
                SELECT el.id, el.task_id, el.status, el.result_text,
                       el.duration_ms, el.executed_at, st.task_name, el.outcome_signal
                FROM task_execution_log el
                LEFT JOIN scheduled_tasks st ON st.id = el.task_id
                WHERE el.agent_id = ?
                ORDER BY el.executed_at DESC
                LIMIT ?
                """,
                (self._agent_id, limit),
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("Failed to get execution history: %s", e)
            return ToolResult.failed(str(e))

        records = []
        for row in rows:
            records.append({
                "id": row[0],
                "task_id": row[1],
                "status": row[2],
                # Same column, older reader — guarding only the new projection
                # would leave this one open on identical rows (#3112 gate-6 P1).
                "result_text": redact_stored_result_text(self.agent, row[3]),
                "duration_ms": row[4],
                "executed_at": row[5],
                "task_name": row[6],
                "outcome_signal": row[7],
            })

        return ToolResult.ok(
            confirmation=f"Found {len(records)} execution record(s)",
            data={"executions": records, "count": len(records)},
        )

    @tool(
        "schedule_self_followups",
        "Show follow-up turns this agent scheduled for itself, and whether "
        "each one fired, is still pending, or was missed",
        category=ToolCategory.UTILITY,
        command_prefix="!schedule self-followups",
    )
    async def schedule_self_followups(self, limit: int = 20) -> ToolResult:
        """Project every ``self_followup`` schedule with its outcome (#3101).

        ``schedule_list`` and ``schedule_history`` each hold half of this:
        the pending row with the intention in ``args_json``, and the
        execution record that says what happened to it. Joining them here is
        what makes a dropped self-scheduled turn visible rather than silent —
        a row whose state is ``missed`` or ``failed`` is a follow-up that was
        promised and did not happen.

        Args:
            limit: Maximum number of follow-up schedules to return (newest
                first, default: 20)
        """
        if not self._db:
            return ToolResult.failed("Database not available")

        try:
            limit = max(1, int(limit))
        except (TypeError, ValueError):
            return ToolResult.failed("limit must be an integer")

        try:
            schedule_now = await scheduler_database_clock(self._db)
            rows = await self._db.fetchall(
                """
                SELECT id, args_json, enabled, created_at, run_at, next_run_at,
                       last_run_at, schedule_kind, terminal_status, terminal_at,
                       lease_owner, lease_expires_at,
                       scheduler_rollout_fenced, scheduler_claim_fenced
                FROM scheduled_tasks
                WHERE agent_id = ? AND task_name = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (self._agent_id, SELF_FOLLOWUP_TASK_NAME, limit),
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("Failed to list self-followup schedules: %s", e)
            return ToolResult.failed(str(e))

        followups = []
        missed = 0
        pending = 0
        for row in rows or []:
            task_id = row[0]
            intent = ""
            session_bound = False
            scheduled_at = None
            args_error = None
            try:
                parsed = json.loads(row[1]) if row[1] else {}
                if isinstance(parsed, dict):
                    parsed = self._redact_conversation_derived_args(
                        SELF_FOLLOWUP_TASK_NAME, parsed
                    )
                    intent = str(parsed.get("intent") or "")
                    session_bound = bool(parsed.get("origin_session_id"))
                    scheduled_at = parsed.get("scheduled_at")
                else:
                    args_error = "args_json is not a JSON object"
            except json.JSONDecodeError as e:
                args_error = f"args_json malformed: {e}"

            disablement = self._schedule_disablement(
                enabled=bool(row[2]),
                schedule_kind=row[7] or "one_shot",
                terminal_status=row[8],
                database_now=schedule_now,
                rollout_fenced=bool(row[12]),
                claim_fenced=bool(row[13]),
                lease_owner=row[10],
                lease_expires_at=row[11],
            )

            execution = None
            try:
                log_row = await self._db.fetchone(
                    """
                    SELECT id, status, result_text, executed_at, attempt_count
                    FROM task_execution_log
                    WHERE task_id = ? AND agent_id = ?
                    ORDER BY executed_at DESC
                    LIMIT 1
                    """,
                    (task_id, self._agent_id),
                )
            except Exception as e:  # noqa: BLE001 - one bad row must not hide the rest
                if is_execution_control_error(e):
                    raise
                logger.warning(
                    "Failed to read execution log for follow-up %s: %s",
                    task_id, e,
                )
                log_row = None
                args_error = args_error or f"execution log unreadable: {e}"
            if log_row:
                execution = {
                    "id": log_row[0],
                    "status": log_row[1],
                    "result_text": redact_stored_result_text(
                        self.agent, log_row[2]
                    ),
                    "executed_at": log_row[3],
                    "attempt_count": log_row[4],
                }

            state = self._self_followup_state(
                disablement_state=disablement.get("state"),
                execution_status=(execution or {}).get("status"),
            )
            if state == "missed":
                missed += 1
            elif state == "pending":
                pending += 1

            followups.append({
                "task_id": task_id,
                "state": state,
                "intent": intent,
                "session_bound": session_bound,
                # ROUTING INTENT, not observed delivery (#3112 review P2).
                # This row is read from ``scheduled_tasks``, which stores no
                # signal id, so the dispatcher's ``surface_record`` — the only
                # thing that knows whether the wake actually reached a pane
                # (no_emitter / emit_failed / buffered / rejected) — cannot be
                # consulted here. Claiming "user_visible" on the strength of a
                # session id being present would report a blank pane as
                # delivered, which is the exact silent-success shape this
                # feature exists to eliminate. Naming it as intent keeps the
                # projection truthful; wiring the signal id through so real
                # delivery can be joined is tracked separately.
                "delivery_intent": (
                    "session_bound" if session_bound else "internal_unattended"
                ),
                "delivery_observed": None,
                "scheduled_at": scheduled_at or row[3],
                "due_at": row[4] or row[5],
                "last_run_at": row[6],
                "terminal_status": row[8],
                "terminal_at": row[9],
                "disablement": disablement,
                "last_execution": execution,
                **({"args_error": args_error} if args_error else {}),
            })

        confirmation = (
            f"{len(followups)} self-scheduled follow-up(s): "
            f"{pending} pending, {missed} missed"
        )
        return ToolResult.ok(
            confirmation=confirmation,
            data={
                "followups": followups,
                "count": len(followups),
                "pending_count": pending,
                "missed_count": missed,
            },
        )

    @staticmethod
    def _self_followup_state(
        *, disablement_state: Optional[str], execution_status: Optional[str]
    ) -> str:
        """Name what happened to one follow-up, without rounding up.

        The execution record wins when there is one: it says what the
        occurrence actually did. Anything unrecognised is reported verbatim
        rather than folded into ``fired``, so a state this projection has not
        been taught about cannot masquerade as a success.
        """
        if execution_status == "claimed":
            return "executing"
        if execution_status == "success":
            return "fired"
        if execution_status == MISSED_COGNITION_STATUS:
            return "missed"
        if execution_status == "skipped_misfire":
            return "missed"
        if execution_status == "failed":
            return "failed"
        if execution_status:
            return execution_status
        if disablement_state == "executing":
            return "executing"
        if disablement_state == "enabled":
            return "pending"
        if disablement_state == "terminal":
            # Terminalized with no execution record of its own.
            return "terminal_without_execution"
        return disablement_state or "unknown"
