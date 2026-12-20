"""RestartCoordinatorFeature — durable, host-mediated restart requests.

Seven agent-facing @tool entry points (request / list / cancel / escalation
acknowledgement plus grant / list / revoke delegation) and an ACTION-mode
``restart_coordinator`` cron entry that scans the durable table and
spawns a detached subprocess to actually restart Kestrel once safety
checks pass. After restart, ``initialize`` sweeps any in-flight
``executing`` rows owned by this agent into ``completed`` and emits a
``restart.completed`` signal so the requesting agent wakes.

The feature owns NO direct dependency on Talon or any other feature.
The safety checks conservatively introspect the agent's existing public
surfaces (``dispatcher.has_in_flight_signals``-style checks treat missing
idleness evidence as busy). The actual restart command is spawned via the CLI
entry point (``kestrel restart``) so the executor doesn't need to know the
runtime layout.
"""

from __future__ import annotations

import asyncio
import glob
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from kestrel_sdk.tools.base import ToolCategory
from kestrel_sdk.tools.result import ToolResult
from kestrel_sovereign.core_lock import (
    SYNC_LOCK_REPORT_ENV,
    LockReportError,
    read_lock_findings_report,
)
from kestrel_sovereign.execution_custody import require_execution_work
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.features.enum_coerce import normalize_choice as _normalize_choice
from kestrel_sovereign.features.scheduler.runner import (
    SCHEDULER_OCCURRENCE_TASK_PREFIX,
    get_current_scheduler_occurrence_task,
    scheduler_occurrence_awaiting_slot,
)
from kestrel_sovereign.features.storage_access import (
    AgentIdentityUnavailable,
    resolve_feature_database,
    resolve_scoped_agent_did,
)
from kestrel_sovereign.multi_agent.process_manager import (
    SERVER_KILL_GRACE_SECONDS,
    SERVER_TERMINATE_TIMEOUT_SECONDS,
)
from kestrel_sovereign.storage.database_clock import database_clock
from kestrel_sovereign.storage.db.interface import TransactionError
from kestrel_sovereign.tools.effect_invocation import (
    current_scheduled_tool_request_id,
)

from .authority import (
    RestartAuthorityError,
    agent_request_bounds_violation,
    agent_request_refusal,
    agent_update_boundary_violation,
    is_agent_request_seal,
    require_restart_request_authority,
)
from .event_store import (
    ensure_restart_status_events_table,
    list_recent_events_for_history,
    record_event as record_status_event,
)
from .events import EVENT_NAME, build_restart_status_event
from .store import (
    KNOWN_OPERATIONS,
    KNOWN_POLICIES,
    KNOWN_STATUSES,
    KNOWN_URGENCIES,
    PENDING_STATES,
    acknowledge_escalation,
    cancel_request_if_owned,
    claim_request_for_execution,
    clear_deferral_started,
    count_requests,
    ensure_restart_requests_table,
    get_request,
    get_request_for_agent,
    insert_request,
    insert_restart_delegation,
    list_requests,
    list_restart_delegations,
    list_requests_needing_wake,
    mark_deferral_started,
    mark_wake_delivered,
    mark_wake_dispatched,
    record_constitution_checks,
    record_update_log,
    resolve_restart_delegation,
    revoke_restart_delegation as revoke_restart_delegation_record,
    update_status,
    verify_restart_authority_at_use,
)
from .update_profiles import (
    KNOWN_UPDATE_PROFILES,
    UpdateStep,
    default_sovereign_repo_path,
    get_update_profile,
    is_valid_target_ref,
    origin_has_tag,
    repo_is_git_checkout,
)

# Cap on captured stdout/stderr per update step kept in the durable log.
_OUTPUT_TAIL_CHARS = 2000

# The update-log step that resolves what the fetch landed to one commit, the
# one every later step and check names (#3832).
_PIN_FETCHED_COMMIT_STEP = "pin_fetched_commit"

# What ``git rev-parse`` prints for a commit: a SHA-1 or SHA-256 object id.
_COMMIT_ID = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")

# The coordinator's tool, which is also the name of the cron task that runs it
# every minute.
_COORDINATOR_TOOL_NAME = "restart_coordinator"

# Active request ids older than this are treated as abandoned markers
# (endpoint cleanup never ran — client disconnect, crashed generator)
# and swept before judging agent liveness. A genuine streaming cognition
# request completes in seconds-to-minutes; 15 minutes is far longer than
# any real turn yet breaks the deadlock well inside the ~20 min window
# observed in #1558.
STALE_ACTIVE_REQUEST_SECONDS = 900

# ``idle_agents_only`` remains the cautious default, but it is bounded.  A
# request that has been continuously blocked for this long advances with an
# explicit escalation event carrying the blocker evidence.  This prevents a
# busy marker or continuously-active requester from starving the only
# coordinator capable of applying its restart forever.
MAX_IDLE_ONLY_DEFERRAL_SECONDS = 1800

# Schedules that fire every minute are admitted in the same scheduler tick as
# ``restart_coordinator``, so the idle check finds them in flight at 0 s every
# time: the requester's own ``wait_reconcile`` held every ``idle_agents_only``
# restart off until ``MAX_IDLE_ONLY_DEFERRAL_SECONDS`` (#3928). When every
# blocker is a scheduler occurrence younger than this, the check waits up to
# this long, once per tick, for them to finish and then evaluates again. An
# occurrence is never exempt: one still running defers the restart as before.
IDLE_SETTLE_SECONDS = 10

# How often that wait looks again.
IDLE_SETTLE_POLL_SECONDS = 0.5

# How often the dispatch watchdog checks the restart child (see
# ``RESTART_DISPATCH_GRACE_SECONDS``).
_DISPATCH_POLL_SECONDS = 0.5

# Failed dispatch attempts for one request in one boot before the coordinator
# stops retrying and rejects it. A permanently broken ``kestrel restart`` would
# otherwise spawn a doomed subprocess every cron tick indefinitely.
MAX_RESTART_DISPATCH_ATTEMPTS = 3

# Delegated whole-host authority is deliberately short lived. The sovereign
# can reissue it, but an agent cannot turn one approval into an indefinite
# administrative role.
MAX_RESTART_DELEGATION_SECONDS = 86_400


def _canonical_update_repo_path(path: str) -> Optional[str]:
    """Resolve one repository path without leaking malformed input failures."""

    try:
        return str(Path(path).expanduser().resolve())
    except (OSError, RuntimeError, ValueError):
        # ``ValueError`` covers embedded NULs; ``RuntimeError`` covers path
        # resolution failures such as symlink loops on supported platforms.
        return None


# An ``executing`` row stamped with THIS boot older than this never had its
# restart happen — the process it was going to kill is still running it. The
# in-dispatch check catches the common case; this is the backstop for a row
# whose verification never ran (feature reloaded, task cancelled, crash
# between the status write and the spawn) and which would otherwise sit in
# ``executing`` forever with no path back (#2667).
STALE_EXECUTING_SECONDS = 600

# How long the watchdog follows a detached restart. A child that exits while
# this process is still alive did not restart it (#2667), and the watch acts on
# that. It ends sooner on either outcome that needs no action: a restart that
# works stops this process, and its shutdown cancels the watch with the rest of
# the feature's tasks. The deadline only bounds a child that hangs.
#
# It is the restart's own stop of this host: ``kestrel terminate`` waits
# ``SERVER_TERMINATE_TIMEOUT_SECONDS`` for it to exit, sends SIGKILL, and
# waits ``SERVER_KILL_GRACE_SECONDS`` more before it judges. Derived from
# those, not set beside them, so a longer stop cannot silently outlast the
# watch and leave a failed restart's row ``executing`` until the stranded-row
# sweep (#3781). The window starts at dispatch, before the child's start-up
# and constitution check, and that offset is no gap: a child refused before
# its stop signal reaches this host exits within seconds, and once the signal
# arrives this host is stopping, so its shutdown or the SIGKILL ends the watch.
#
# This is the in-process host's stop. A fleet of standalone agents is stopped
# one deadline after another before the host, which can outlast it (#3791).
RESTART_DISPATCH_GRACE_SECONDS = (
    SERVER_TERMINATE_TIMEOUT_SECONDS + SERVER_KILL_GRACE_SECONDS
)

# Per-process boot identifier (#1796). Generated once at import, so it is
# stable for the lifetime of THIS host process and differs from any prior
# process. It is stamped onto a restart row at the moment the row crosses
# into ``executing`` and read by the post-restart sweep: a row whose stamp
# differs from this id was left ``executing`` by a PRIOR process — proof
# the restart already happened, so wake the requester. A row stamped with
# THIS id is a restart still in flight (or a detached restart that failed
# to kill the parent) within the live process and must NOT be falsely
# terminalized as ``completed``; it stays visibly ``executing``.
_PROCESS_BOOT_ID = uuid.uuid4().hex

# The two points at which the constitution adoption gate judges a request
# (#3517), as its recorded checks name them (#3522): the revision an update
# fetched, before checkout; and the code installed on disk, judged in a fresh
# interpreter, before any restart.
_FETCHED_REVISION_CHECK = "fetched_revision"
_INSTALLED_CODE_CHECK = "installed_code"

logger = logging.getLogger(__name__)


class _ConstitutionChecksUnrecorded(RuntimeError):
    """The adoption gate's checks could not be recorded on the request.

    A recorded check is a precondition of the restart it justifies (#3522):
    without it a completed restart is indistinguishable from one the gate
    never judged. The request is left retryable rather than dispatched, and
    rather than refused, since a storage failure says nothing about the
    constitution.
    """


# Synonyms LLMs reliably reach for that map cleanly onto the canonical
# enum sets. The middle urgency is ``normal``, but every model defaults to
# the universal low/medium/high taxonomy — accept ``medium`` rather than
# hard-failing the call. ``urgent``/``emergency`` likewise map to the
# nearest canonical rung. Normalization is case-insensitive.
_URGENCY_ALIASES = {
    "medium": "normal",
    "med": "normal",
    "moderate": "normal",
    "default": "normal",
    "urgent": "high",
    "important": "high",
    "emergency": "critical",
    "highest": "critical",
    "p0": "critical",
    "p1": "high",
    "p2": "normal",
    "p3": "low",
}
# Policy synonyms: the canonical values are verbose, so map the obvious
# shorthands onto them.
_POLICY_ALIASES = {
    "idle_only": "idle_agents_only",
    "idle": "idle_agents_only",
    "when_idle": "idle_agents_only",
    "timeout": "allow_busy_after_timeout",
    "after_timeout": "allow_busy_after_timeout",
    "busy_after_timeout": "allow_busy_after_timeout",
    "manual": "manual_only",
    "explicit": "manual_only",
}
# Status synonyms for the ``list_restart_requests`` filter.
_STATUS_ALIASES = {
    "cancelled": "canceled",
    "complete": "completed",
    "done": "completed",
    "running": "executing",
    "in_progress": "executing",
    "in-progress": "executing",
    "denied": "rejected",
}
# The ``list_restart_requests`` status value that asks for every status. The
# chat command binds by position, status first, so ``!restart list all 50`` is
# how a count is asked for without a filter.
_ALL_STATUSES = "all"

# Bounds on one ``list_restart_requests`` page (#4607). The table only grows:
# on a long-lived agent, 222 rows came back as 1.7M characters in one call,
# and the post-restart wake turn's subagent reading them was refused by the
# context-budget guard twice. Any row outside a page is still one
# ``get_restart_request`` away. The tool description states both numbers
# literally (the feature inventory reads it from source), and a test holds
# the two together.
RESTART_LIST_DEFAULT_LIMIT = 20
RESTART_LIST_MAX_LIMIT = 100


def _lock_findings_fields(report: Path) -> Dict[str, Any]:
    """The lock findings a ``feature_sync`` step wrote to *report*, as outcome fields.

    ``lock_findings`` is every finding, whole: the step's output keeps only
    its tail, which enough findings outrun (#3324). An empty list means the
    venv was compared and nothing was below the lock. When there is no usable
    report it is None, and ``lock_findings_unavailable`` says why. Each finding
    is logged at WARNING here too, since the sync's own log went to the step's
    captured stderr, not to this process's log.
    """
    try:
        findings = read_lock_findings_report(report)
    except LockReportError as exc:
        reason = f"the lock report the sync wrote will not read: {exc}"
        logger.warning("restart_coordinator: feature sync: %s", reason)
        return {"lock_findings": None, "lock_findings_unavailable": reason}
    if findings is None:
        reason = (
            "the sync wrote no lock report: it ended before comparing the venv "
            "with uv.lock, or the code it ran predates the report"
        )
        logger.info("restart_coordinator: feature sync: %s", reason)
        return {"lock_findings": None, "lock_findings_unavailable": reason}
    for finding in findings:
        logger.warning("restart_coordinator: feature sync: %s", finding["message"])
    return {"lock_findings": findings}


def _tail(raw: Any) -> str:
    """Decode subprocess output bytes and keep the trailing tail only."""
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw)
    text = text.strip()
    if len(text) > _OUTPUT_TAIL_CHARS:
        return text[-_OUTPUT_TAIL_CHARS:]
    return text


# Background-task name prefixes for *infrastructure* work that must never
# hold off an idle restart (#1626). Each of these shapes held
# ``idle_agents_only`` off by being counted as "busy" — most of them forever:
#   - ``durable_signal_log`` — fire-and-forget log writes that complete in
#     well under a second but are minted continuously by heartbeats/scheduler
#     ticks, so one is almost always alive when the idle check runs. Covers
#     both ``durable_signal_log:`` and ``durable_signal_log_writer:``.
#     NOTE these are currently dispatcher-owned (``_outcome_log_tasks``) and
#     so do not reach the agent set this predicate reads — the entry is kept
#     because the exclusion is a statement of INTENT about this class of task,
#     and because the old ``signal_log:`` spelling listed here had been dead
#     since #2713 renamed them, which is the same list-drifts-from-reality
#     failure #2665 is about.
#   - ``a2a_question_expiry_sweep`` — an intentionally permanent ``while
#     True`` maintenance daemon (peers feature) that never completes.
#   - ``a2a_question_supervisor:`` — the sender-side SSE subscription
#     supervisor spawned by ``send_a2a_question`` (covers both the live
#     ``a2a_question_supervisor:<recipient>:<task_id>`` name and the
#     ``a2a_question_supervisor:replay:...`` startup-replay variant). It is
#     a passive, deadline-bounded wait for a peer's answer, NOT held
#     cognition: the correlation lives durably in ``pending_a2a_questions``
#     and the startup replay re-arms an in-flight supervisor (or terminalizes
#     a past-deadline row) after a restart, so killing one to restart loses
#     nothing. Counting it wedged ``idle_agents_only`` with a phantom "N
#     background tasks in flight" that survived restarts while the task store
#     read empty — an unanswered question during a peer/model outage pinned
#     the count immortally (#2666). Safe to exclude only BECAUSE the
#     supervisor is deadline-bounded (it exits at ``timeout_seconds`` and
#     replay expires past-deadline rows); do not exclude any peer wait that
#     lacks that guarantee.
#   - ``isolated-feature:`` — the pre-existing child-process supervisor. It is
#     a permanent lifecycle daemon, not agent cognition. Excluding it changes
#     prior ``idle_agents_only`` behavior intentionally: merely hosting an
#     isolated child no longer pins a requested restart forever; shutdown owns
#     and terminates the supervisor before restart.
#   - ``isolated-feature-idle:`` — the permanent idle-retirement monitor. Its
#     only work is observing the already-recorded activity generation and
#     retiring an eligible child, so it must not make that agent appear busy.
#   - ``isolated-runtime-telemetry:`` — advisory, coalesced telemetry delivery.
#     It neither admits user work nor owns lifecycle progress, and shutdown
#     cancels the exact tracked task before restart.
#   - ``wait_fallback_reconcile`` — the mandatory WaitFeature's permanent
#     ``while True`` fallback driver for the wait reconciler (#2729). Because
#     WaitFeature is mandatory, EVERY booted agent carries this task for its
#     whole lifetime, so from #2729 on no agent was ever idle to this gate:
#     every ``idle_agents_only`` restart waited out
#     ``MAX_IDLE_ONLY_DEFERRAL_SECONDS`` and the reason blamed whichever
#     co-hosted agent the fleet walk reached first (#3347). It stays in the
#     agent set on purpose — it is feature-owned and must be cancelled on
#     disable and at shutdown. Excluding it loses nothing a restart could
#     harm: a reconcile tick is the same bookkeeping the ``wait_reconcile``
#     cron performs inline (which this gate never saw), signal-mode watches
#     are durable and re-arm after restart, and any wake a tick enqueues is a
#     separate ``signal_dispatch:*`` task that still defers.
#   - ``durable_signal_owner_heartbeat:`` — the durable dispatcher's owner
#     liveness tick (#2713). A fresh short task every third of the owner
#     stale window (~40s), forever, so one is often alive when this check
#     runs — and it can sit on a contended storage write for longer. It stays
#     tracked because the dispatcher cancels and drains it before closing
#     storage. Its only work is renewing this process's owner row and
#     requeueing stale foreign leases, which a restart's own startup recovery
#     repeats; any cognition it wakes runs as ``durable_cognition:*``, which
#     still defers.
# Runtime-owned periodic loops below are infrastructure, not perpetual user
# work. Shutdown joins them. Actual scheduler occurrences are separately
# tracked and still defer restart, as do active requests and signal dispatch.
# None is user/signal work; real work (``signal_dispatch:*``) still
# defers a restart. The name is already stamped on the task at creation —
# it was just never read here. Runtime-owned services carry their ownership
# marker; these names cover bookkeeping published through the ordinary tracker.
_INFRA_TASK_PREFIXES = (
    "durable_signal_log",
    "a2a_question_expiry_sweep",
    "a2a_question_supervisor:",
    "isolated-feature:",
    "isolated-feature-idle:",
    "isolated-runtime-telemetry:",
    "wait_fallback_reconcile",
    "durable_signal_owner_heartbeat:",
    "health-worker:",
)
_INFRA_TASK_NAMES = frozenset({
    "resume-monitor", "heartbeat-runtime", "scheduler-supervisor",
    "scheduler-runtime-telemetry",
    "delivery-queue-worker",
    # Feature-owned bookkeeping: any workflow effect it admits is separately
    # tracked. The resident daemon is joined on disable/shutdown, not user work.
    "workflows:lease-recovery",
    "native_a2a_question_recovery",
})


def _is_infra_background_task(task) -> bool:
    """True if ``task`` is fire-and-forget infrastructure bookkeeping that
    must not gate an idle restart (e.g. ``signal_log:*`` writes)."""
    if getattr(task, "_kestrel_runtime_service", False) is True:
        return True
    try:
        name = task.get_name() or ""
    except Exception:
        return False
    return name in _INFRA_TASK_NAMES or name.startswith(_INFRA_TASK_PREFIXES)


# How many task KINDS to describe individually in a deferral reason before
# summarising the rest. The bound exists because a deferring request writes a
# status-event row every cron tick (``* * * * *``) with no dedupe, so an
# unbounded reason accumulates in the event store for as long as the restart
# stays wedged.
_MAX_NAMED_BUSY_KINDS = 5

# Single task names are capped so one pathological name cannot dominate.
_MAX_BUSY_NAME_CHARS = 80


def _task_age_seconds(task, now: float) -> Optional[float]:
    """How long ``task`` has been running, or ``None`` if unstamped."""
    started = getattr(task, "_kestrel_started_at", None)
    if not isinstance(started, (int, float)):
        return None
    return max(0.0, now - started)


def _is_settleable_occurrence(task, now: float) -> bool:
    """A blocking task the idle check may wait out before deferring (#3928).

    Only a running scheduler occurrence admitted less than
    ``IDLE_SETTLE_SECONDS`` ago. One still queued behind its runner's
    concurrency cap has not started, and the slot it needs may be the one
    the inspecting ``restart_coordinator`` occurrence holds. One without a
    start stamp cannot be shown to be young.
    """
    try:
        name = task.get_name() or ""
    except AttributeError:
        return False
    if not name.startswith(SCHEDULER_OCCURRENCE_TASK_PREFIX):
        return False
    if scheduler_occurrence_awaiting_slot(task):
        return False
    age = _task_age_seconds(task, now)
    return age is not None and age < IDLE_SETTLE_SECONDS


class _IdleSettleBudget:
    """The one settle wait a coordinator tick may spend (#3928).

    Spent by the first evaluation that waits, so a tick evaluating several
    requests still waits at most ``IDLE_SETTLE_SECONDS`` before deferring.
    """

    def __init__(self) -> None:
        self.spent = False


def _format_age(seconds: Optional[float]) -> str:
    if seconds is None:
        return "age unknown"
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m"
    return f"{int(seconds // 3600)}h"


def _describe_background_tasks(
    tasks, now: Optional[float] = None, *, kinds_only: bool = False,
) -> str:
    """Describe the tasks blocking an idle restart, not just how many (#2665).

    A bare count ("2 background tasks in flight") cannot be reconciled against
    anything: the live report of two in-flight tasks alongside a task store
    returning zero rows was undiagnosable precisely because the coordinator
    never said WHICH handles it meant.

    Grouped by KIND and ordered OLDEST FIRST, both deliberately:

    - Truncating a flat list sorted by name hides whatever sorts late. Six
      ``a2a_*`` tasks would push a wedged ``signal_dispatch:*`` past the bound
      and out of the string — the bound doing the opposite of its job at
      exactly the moment it engages. Collapsing by kind means no kind can be
      truncated away by the volume of another.
    - Age is what separates "busy" from "wedged", and #2665's symptom was a
      duration symptom. Oldest first puts the likely culprit at the front.

    ``kinds_only`` labels each group by its KIND alone — never an example
    name — for a co-hosted agent's tasks (#3347). The per-instance tail is
    where a name carries a signal id, a peer counterparty or a DID; the kind
    names a code path, not a counterparty. Hiding even that left a sibling's permanent task unidentifiable from
    outside for two months while it held every restart off.
    """
    now = time.monotonic() if now is None else now
    kinds: Dict[str, Dict[str, Any]] = {}
    for task in tasks:
        try:
            name = task.get_name() or "<unnamed>"
        except Exception:
            name = "<unnamed>"
        name = name[:_MAX_BUSY_NAME_CHARS]
        # Kind is the stable leading segment; the tail is the per-instance id.
        kind = name.split(":", 1)[0] if ":" in name else name
        age = _task_age_seconds(task, now)
        entry = kinds.setdefault(
            kind, {"count": 0, "oldest": None, "example": name},
        )
        entry["count"] += 1
        if age is not None and (
            entry["oldest"] is None or age > entry["oldest"]
        ):
            entry["oldest"] = age
            entry["example"] = name

    def _sort_key(item):
        # Oldest first; unstamped last but still ahead of nothing.
        oldest = item[1]["oldest"]
        return (0 if oldest is not None else 1, -(oldest or 0.0), item[0])

    ordered = sorted(kinds.items(), key=_sort_key)
    shown = ordered[:_MAX_NAMED_BUSY_KINDS]
    parts = []
    for kind, entry in shown:
        label = kind if kinds_only else entry["example"]
        if entry["count"] > 1:
            label = f"{label} x{entry['count']}"
        parts.append(f"{label} ({_format_age(entry['oldest'])})")
    remaining = len(ordered) - len(shown)
    if remaining > 0:
        parts.append(f"+{remaining} more kind(s)")
    return ", ".join(parts)


class RestartCoordinatorFeature(Feature):
    """Durable restart-request surface for agents (#1512)."""

    @property
    def tool_description(self) -> str:
        return (
            "Request a safe Kestrel host restart and track its outcome. "
            "Agent files a request; host coordinator executes when safe. "
            "A plain restart NEVER updates code. To pull/install a new ref "
            "before restarting, set operation='update_then_restart' with an "
            "explicit, allowlisted update profile — that step is always "
            "explicit and audited, never an implicit side effect of restart."
        )


    def _scoped_agent_did(self) -> str:
        """This agent's DID through the shared guard, the scope every
        restart-coordinator read and write is bound to (#3251). Raises
        ``AgentIdentityUnavailable``; callers turn that into their own
        refusal rather than binding an empty subject.
        """
        return resolve_scoped_agent_did(self.agent)

    async def initialize(self):
        # Request ids whose restart.completed wake is currently being
        # supervised by a background ack task in THIS process. Guards the
        # cron-tick retry from re-enqueuing a duplicate wake while a long
        # cognition turn is still in flight (#1796).
        self._inflight_restart_acks = self._restart_ack_guards()
        # request_id -> monotonic time THIS process crossed it into
        # ``executing``. Used to tell a dispatch still in flight from one that
        # silently failed, without a schema column: a row stamped with this
        # boot id but absent here has no dispatch behind it (#2667).
        self._executing_since: Dict[str, float] = {}
        # Failed dispatch attempts per request in THIS boot, so a permanently
        # broken restart stops being retried rather than flapping forever.
        self._dispatch_failures: Dict[str, int] = {}
        # When THIS feature instance came up. The boot id is module-scoped but
        # this map is per-instance, so a reload must not treat the previous
        # instance's in-flight dispatches as orphans the moment it starts.
        self._instance_started_at = time.monotonic()
        # Instance-level so a host (or a test) can tune how long to wait
        # before concluding a dispatched restart never happened.
        self._restart_dispatch_grace = RESTART_DISPATCH_GRACE_SECONDS
        self._db = resolve_feature_database(self.agent)
        if self._db is not None:
            try:
                await ensure_restart_requests_table(self._db)
                logger.info(
                    "RestartCoordinatorFeature: restart_requests table ready"
                )
            except Exception as e:
                # Fail CLOSED. Every read projects the full column list, so a
                # half-migrated table makes each one raise — and merely
                # warning here left the feature reporting itself enabled while
                # waking nobody for the whole boot, which is exactly what the
                # store's post-migration verification exists to prevent.
                # Dropping the handle degrades the coordinator explicitly:
                # its tools report storage unavailable and the sweep no-ops,
                # instead of looking healthy and doing nothing.
                logger.error(
                    "RestartCoordinatorFeature: restart_requests schema is "
                    "not usable; disabling coordinator storage for this "
                    "boot: %s", e,
                )
                self._db = None
        if self._db is not None:
            try:
                # #1562 — typed restart-status event records. Additive
                # CREATE TABLE IF NOT EXISTS, no existing column touched.
                await ensure_restart_status_events_table(self._db)
                logger.info(
                    "RestartCoordinatorFeature: "
                    "restart_status_events table ready"
                )
            except Exception as e:
                logger.warning(
                    "RestartCoordinatorFeature: "
                    "status-event table init failed: %s", e,
                )

        # Self-register the restart.completed signal source on the
        # agent's signal registry. Owning the registration here keeps
        # it co-located with the feature so when this package eventually
        # extracts to an external feature, the registration travels
        # with it.
        registry = getattr(self.agent, "signal_registry", None)
        if registry is not None and hasattr(registry, "register_with_policy"):
            from kestrel_sovereign.signals import RegistrationPolicy
            from kestrel_sovereign.signals.sources.restart import (
                build_restart_completed_registration,
            )
            # OPTIONAL policy (#2522): idempotent on a second initialize(); an
            # existing restart.completed with a DIFFERENT contract is reported
            # rather than swallowed by a broad except. Never raises.
            # Registered AS THIS FEATURE, so the base-class shutdown / boot
            # rollback releases it (#2522 P2, #3074).
            self._register_signal_sources(
                build_restart_completed_registration(),
                RegistrationPolicy.OPTIONAL,
            )

        # A successful restart orphans its child's stderr file (this process
        # dies before it can clean up), so boot is the only place that can.
        self._sweep_orphaned_restart_stderr()

        # Recover any row left in ``updating`` by a host that went down
        # mid-update (operator restart, crash) BEFORE the executing
        # sweep — such a row never reached the restart and must be
        # retried, not reported as a completed update-and-restart.
        await self._reset_interrupted_updates()

        # NOTE: the post-restart wake sweep does NOT run here. ``initialize``
        # runs during the feature-load phase — BEFORE the agent builds its
        # memory system + context manager — so a COGNITION wake dispatched now
        # cannot run a turn (it would defer/retry, the slow path the Sovereign
        # flagged). The sweep is fired from ``on_agent_ready`` instead, which the
        # agent calls at the END of initialize() once everything is up, so the
        # FIRST wake attempt succeeds immediately. The cron tick remains the
        # backstop for undelivered wakes (#1809).

    def _restart_ack_guards(self) -> set:
        """The original pending-row guard belongs to the Agent, not a feature.

        Replacement instances borrow the SAME existing set. No second index or
        terminal history is created; original producer callbacks retire its
        entries only when their dispatch and acknowledgement have settled.
        """
        guards = vars(self.agent).get("_inflight_restart_acks")
        if guards is None:
            guards = vars(self).get("_inflight_restart_acks", set())
            self.agent._inflight_restart_acks = guards
        self._inflight_restart_acks = guards
        return guards

    async def shutdown(self) -> None:
        """Stop owned wake acknowledgements before shared storage shuts down.

        The agent owns the dispatcher task and the shared database; this
        feature owns only the acknowledgement task that observes delivery and
        writes ``wake_delivered``. A withdrawn observer leaves the original
        dispatch's guard in place until its completion callback retains any
        late native control. Disabling this feature never cancels that borrowed
        producer or turns its still-pending work into retryable absence.
        """
        await super().shutdown()

    def _restart_ack_release(self, row_id):
        """One reservation's idempotent retirement; late callbacks are inert."""
        guards = self._restart_ack_guards()
        released = False
        def release():
            nonlocal released
            if not released:
                released = True
                guards.discard(row_id)
        return release

    def get_router(self):
        """Expose the restart status-event API for chat-history reload.

        Lets the Console repaint the restart status-bubble trail when a
        conversation is loaded (#1816). Mounted dynamically so the route
        only exists when this feature is loaded.
        """
        from kestrel_sovereign.endpoints.restart_events import router
        return router

    async def on_agent_ready(self, agent=None) -> List[asyncio.Task[Any]]:
        """Agent fully initialized (memory + context manager + dispatcher up).

        The agent calls this at the very end of ``initialize()``. Running the
        post-restart wake sweep here — rather than in ``initialize`` — means the
        first ``restart.completed`` COGNITION dispatch happens against a
        ready-to-think agent, so it wakes the requester immediately instead of
        deferring and waiting up to a full cron interval (#1809). Best-effort:
        the cron tick is the backstop, so a transient failure here never wedges
        the wake.
        """
        try:
            return await self._reap_post_restart_rows()
        except Exception as e:  # never let readiness wiring break boot
            from kestrel_sovereign.execution_custody import is_execution_control_error
            if is_execution_control_error(e):
                raise
            logger.warning("post-restart wake sweep on_agent_ready failed: %s", e)
            return []

    @tool(
        name="grant_restart_delegation",
        description=(
            "Sovereign-only: grant one agent a short-lived, revocable, signed "
            "whole-host restart delegation. The subject DID and exact "
            "operation are mandatory. update_then_restart additionally binds "
            "one explicit repository, target ref, update profile, and "
            "migration choice. A delegation is not an admin role and grants "
            "nothing outside these bounds. Returns its delegation_id."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!restart grant-delegation",
    )
    async def grant_restart_delegation(
        self,
        subject_agent_did: str,
        operation: str = "restart_only",
        expires_in_seconds: int = 3600,
        update_profile: str = "",
        target_ref: str = "",
        repo_path: str = "",
        allow_migrations: bool = False,
    ) -> ToolResult:
        try:
            require_restart_request_authority()
        except RestartAuthorityError as error:
            return ToolResult.failed(
                str(error), data={"created": False, "authority": "required"}
            )
        subject_agent_did = (subject_agent_did or "").strip()
        if not subject_agent_did or not subject_agent_did.startswith("did:"):
            return ToolResult.failed(
                "subject_agent_did must be an explicit DID",
                data={"created": False},
            )
        try:
            local_agent_did = self._scoped_agent_did()
        except AgentIdentityUnavailable:
            return ToolResult.failed(
                "Restart coordinator requires the agent's durable identity",
                data={"created": False},
            )
        if subject_agent_did != local_agent_did:
            return ToolResult.failed(
                "subject_agent_did must identify this agent; restart "
                "delegations are stored in the subject agent's authority store",
                data={"created": False},
            )
        if operation not in KNOWN_OPERATIONS:
            return ToolResult.failed(
                f"operation must be one of {sorted(KNOWN_OPERATIONS)}; "
                f"got {operation!r}",
                data={"created": False},
            )
        if (
            not isinstance(expires_in_seconds, int)
            or isinstance(expires_in_seconds, bool)
            or not 1 <= expires_in_seconds <= MAX_RESTART_DELEGATION_SECONDS
        ):
            return ToolResult.failed(
                "expires_in_seconds must be an integer between 1 and "
                f"{MAX_RESTART_DELEGATION_SECONDS}",
                data={"created": False},
            )
        update_repo_path = ""
        update_target_ref = ""
        if operation == "restart_only":
            if any((update_profile, target_ref, repo_path, allow_migrations)):
                return ToolResult.failed(
                    "restart_only delegation cannot carry update bounds",
                    data={"created": False},
                )
        else:
            if update_profile not in KNOWN_UPDATE_PROFILES:
                return ToolResult.failed(
                    "update_then_restart delegation requires a known "
                    f"update_profile; got {update_profile!r}",
                    data={"created": False},
                )
            update_target_ref = (target_ref or "").strip()
            if not is_valid_target_ref(update_target_ref):
                return ToolResult.failed(
                    "update_then_restart delegation requires a valid target_ref",
                    data={"created": False},
                )
            if not (repo_path or "").strip():
                return ToolResult.failed(
                    "update_then_restart delegation requires an explicit repo_path",
                    data={"created": False},
                )
            canonical_repo_path = _canonical_update_repo_path(repo_path)
            if canonical_repo_path is None:
                return ToolResult.failed(
                    "update_then_restart delegation repo_path is invalid",
                    data={"created": False},
                )
            update_repo_path = canonical_repo_path
            if not repo_is_git_checkout(update_repo_path):
                return ToolResult.failed(
                    "update_then_restart delegation repo_path must be a local "
                    "git checkout",
                    data={"created": False},
                )
            profile = get_update_profile(update_profile)
            if allow_migrations and (
                profile is None or not profile.supports_migrations
            ):
                return ToolResult.failed(
                    f"update profile {update_profile!r} does not allow migrations",
                    data={"created": False},
                )
        if self._db is None:
            return ToolResult.failed(
                "Restart coordinator storage unavailable",
                data={"created": False},
            )
        try:
            delegation = await insert_restart_delegation(
                self._db,
                subject_agent_did=subject_agent_did,
                operation=operation,
                update_repo_path=update_repo_path,
                update_target_ref=update_target_ref,
                update_profile=(
                    update_profile if operation == "update_then_restart" else ""
                ),
                update_allow_migrations=bool(allow_migrations),
                expires_in_seconds=expires_in_seconds,
            )
        except RestartAuthorityError as error:
            return ToolResult.failed(
                str(error), data={"created": False, "authority": "required"}
            )
        return ToolResult.ok(
            confirmation=(
                "Granted scoped restart delegation "
                f"{delegation.delegation_id} to {subject_agent_did}"
            ),
            data={"created": True, "delegation": delegation.to_public_dict()},
        )

    @tool(
        name="list_restart_delegations",
        description=(
            "List this agent's own restart delegations and whether each is "
            "active, expired, or revoked. Signed authority bytes are never returned."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!restart list-delegations",
    )
    async def list_restart_delegations(self) -> ToolResult:
        if self._db is None:
            return ToolResult.failed("Restart coordinator storage unavailable")
        try:
            subject = self._scoped_agent_did()
        except AgentIdentityUnavailable:
            return ToolResult.failed(
                "Restart coordinator requires the agent's durable identity"
            )
        delegations = await list_restart_delegations(
            self._db, subject_agent_did=subject
        )
        return ToolResult.ok(
            confirmation=f"Found {len(delegations)} restart delegation(s)",
            data={"count": len(delegations), "delegations": delegations},
        )

    @tool(
        name="revoke_restart_delegation",
        description=(
            "Sovereign-only: durably revoke a signed restart delegation by id. "
            "Revocation is idempotent and is rechecked before update and restart use."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!restart revoke-delegation",
    )
    async def revoke_restart_delegation(self, delegation_id: str) -> ToolResult:
        try:
            require_restart_request_authority()
        except RestartAuthorityError as error:
            return ToolResult.failed(
                str(error), data={"revoked": False, "authority": "required"}
            )
        if self._db is None:
            return ToolResult.failed(
                "Restart coordinator storage unavailable",
                data={"revoked": False},
            )
        normalized = (delegation_id or "").strip()
        try:
            revoked, receipt = await revoke_restart_delegation_record(
                self._db, normalized
            )
        except RestartAuthorityError as error:
            return ToolResult.failed(
                str(error),
                data={"revoked": False, "authority": "required"},
            )
        if not revoked:
            return ToolResult.failed(
                "Restart delegation not found",
                data={"revoked": False, "delegation_id": normalized},
            )
        return ToolResult.ok(
            confirmation=f"Revoked restart delegation {normalized}",
            data={
                "revoked": True,
                "delegation_id": normalized,
                **(receipt or {}),
            },
        )

    @tool(
        name="request_restart",
        description=(
            "File a durable whole-host restart request. An agent may file one "
            "from its own work, with no sovereign caller, inside the "
            "agent-requestable bounds: operation='restart_only', or "
            "operation='update_then_restart' with a known update_profile, "
            "the default Sovereign checkout (omit repo_path), target_ref set "
            "to that checkout's default branch, and allow_migrations=false. "
            "Anything wider (another ref, repository, or profile, or "
            "migrations) requires the endpoint-authenticated sovereign API "
            "key or an explicit delegation_id for this agent and those exact "
            "bounds; the refusal names the exceeded bound. The exact "
            "operation/update bounds are sealed durably and re-verified by "
            "the host coordinator, which executes when every agent is idle "
            "or, per policy, after a bounded timeout.\n\n"
            "urgency: one of low|normal|high|critical (default 'normal'); "
            "common synonyms are accepted ('medium'→normal, 'urgent'→high, "
            "'emergency'→critical). Higher urgency is executed first.\n"
            "policy: one of idle_agents_only|allow_busy_after_timeout|"
            "manual_only (default 'idle_agents_only'):\n"
            "  - idle_agents_only: wait for every co-hosted agent to become "
            "idle; after a bounded continuous deferral, emit an audited "
            "escalation and proceed so one blocker cannot starve the host.\n"
            "  - allow_busy_after_timeout: prefer idle, but execute anyway "
            "once the request has aged past the busy timeout even if the "
            "agent is still busy.\n"
            "  - manual_only: never auto-execute; the row waits for an "
            "explicit dispatch.\n\n"
            "operation='restart_only' (default) restarts the current code "
            "and NEVER updates it. operation='update_then_restart' first "
            "runs an explicit, allowlisted update profile (e.g. "
            "'sovereign_local_uv_sync': git fetch + checkout target_ref + "
            "uv sync) against a local checkout, then restarts into the new "
            "code. Update mode requires update_profile and target_ref; "
            "repo_path defaults to the local Sovereign checkout. "
            "Updating/installing is always explicit and audited — it is "
            "never an implicit side effect of a plain restart.\n\n"
            "Returns: data={created: bool, request: <public dict>}. The "
            "filed request's id is at data.request.id (NOT a top-level "
            "request_id) — pass it to get_restart_request or "
            "cancel_restart_request."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!restart request",
    )
    async def request_restart(
        self,
        reason: str,
        urgency: str = "normal",
        policy: str = "idle_agents_only",
        desired_window: str = "",
        operation: str = "restart_only",
        update_profile: str = "",
        target_ref: str = "",
        repo_path: str = "",
        allow_migrations: bool = False,
        delegation_id: str = "",
    ) -> ToolResult:
        if not reason or not reason.strip():
            return ToolResult.failed(
                "reason is required",
                data={"created": False},
            )
        urgency = _normalize_choice(urgency, _URGENCY_ALIASES)
        if urgency not in KNOWN_URGENCIES:
            return ToolResult.failed(
                f"urgency must be one of {sorted(KNOWN_URGENCIES)}; "
                f"got {urgency!r}",
                data={"created": False},
            )
        policy = _normalize_choice(policy, _POLICY_ALIASES)
        if policy not in KNOWN_POLICIES:
            return ToolResult.failed(
                f"policy must be one of {sorted(KNOWN_POLICIES)}; "
                f"got {policy!r}",
                data={"created": False},
            )
        if operation not in KNOWN_OPERATIONS:
            return ToolResult.failed(
                f"operation must be one of {sorted(KNOWN_OPERATIONS)}; "
                f"got {operation!r}",
                data={"created": False},
            )

        if self._db is None:
            return ToolResult.failed(
                "Restart coordinator storage unavailable",
                data={"created": False},
            )
        try:
            agent_id = self._scoped_agent_did()
        except AgentIdentityUnavailable:
            return ToolResult.failed(
                "Restart coordinator requires the agent's durable identity",
                data={"created": False},
            )
        delegation_id = (delegation_id or "").strip()
        agent_request = False
        if not delegation_id:
            # Authority is checked before update-mode path discovery or checkout
            # inspection. A caller who cannot request a whole-host mutation must
            # not be able to use its validation errors as a filesystem oracle.
            try:
                require_restart_request_authority()
            except RestartAuthorityError:
                # No sovereign caller: this is the agent's own request (#3339),
                # allowed only inside the agent-requestable bounds. Screen the
                # values the row would store. A caller-supplied repo_path is
                # compared lexically to the default checkout, never resolved or
                # inspected, so an out-of-bounds path learns nothing about the
                # filesystem; the seal and every executor re-check the bounds.
                updating = operation == "update_then_restart"
                requested_repo = (repo_path or "").strip() if updating else ""
                if updating and not requested_repo:
                    requested_repo = default_sovereign_repo_path()
                exceeded = agent_request_bounds_violation(
                    operation=operation,
                    policy=policy,
                    update_repo_path=(
                        os.path.normpath(requested_repo) if requested_repo else ""
                    ),
                    update_target_ref=(
                        (target_ref or "").strip() if updating else ""
                    ),
                    update_profile=update_profile if updating else "",
                    update_allow_migrations=bool(allow_migrations),
                )
                if exceeded is not None:
                    return ToolResult.failed(
                        agent_request_refusal(*exceeded),
                        data={
                            "created": False,
                            "authority": "required",
                            "exceeded_bound": exceeded[0],
                        },
                    )
                agent_request = True

        # Validate and normalise the update-mode parameters up front so an
        # unsafe/unknown profile never reaches the durable table.
        update_repo_path = ""
        update_target_ref = ""
        if operation == "update_then_restart":
            if update_profile not in KNOWN_UPDATE_PROFILES:
                return ToolResult.failed(
                    "update_then_restart requires a known update_profile; "
                    f"got {update_profile!r}. Allowed: "
                    f"{sorted(KNOWN_UPDATE_PROFILES)}",
                    data={"created": False},
                )
            update_target_ref = (target_ref or "").strip()
            if not is_valid_target_ref(update_target_ref):
                return ToolResult.failed(
                    "update_then_restart requires a valid target_ref "
                    "(branch/tag/sha); "
                    f"got {target_ref!r}",
                    data={"created": False},
                )
            update_repo_path = (repo_path or "").strip()
            if not update_repo_path and not delegation_id:
                update_repo_path = default_sovereign_repo_path()
            if delegation_id and not update_repo_path:
                return ToolResult.failed(
                    "delegated update_then_restart requires the explicit "
                    "repo_path bound by its delegation",
                    data={"created": False, "authority": "required"},
                )

        if delegation_id:
            delegation, authority_reason = await resolve_restart_delegation(
                self._db,
                delegation_id,
                subject_agent_did=agent_id,
                operation=operation,
                update_repo_path=update_repo_path,
                update_target_ref=update_target_ref,
                update_profile=(
                    update_profile if operation == "update_then_restart" else ""
                ),
                update_allow_migrations=bool(allow_migrations),
            )
            if delegation is None:
                return ToolResult.failed(
                    authority_reason,
                    data={"created": False, "authority": "required"},
                )

        if operation == "update_then_restart":
            canonical_repo_path = _canonical_update_repo_path(update_repo_path)
            if canonical_repo_path is None:
                return ToolResult.failed(
                    "update_then_restart repo_path is invalid",
                    data={"created": False},
                )
            # A delegated path is signed in canonical form; refusing aliases
            # prevents a symlink retarget from widening the signed repository.
            if delegation_id and canonical_repo_path != update_repo_path:
                return ToolResult.failed(
                    "delegated repo_path no longer resolves to its signed bound",
                    data={"created": False, "authority": "required"},
                )
            update_repo_path = canonical_repo_path
            if not repo_is_git_checkout(update_repo_path):
                return ToolResult.failed(
                    "update_then_restart requires repo_path to be a local "
                    "git checkout; "
                    f"got {update_repo_path!r}. Pass repo_path explicitly.",
                    data={"created": False},
                )

        # Record the in-flight chat/agent turn that filed this request so
        # the coordinator can ignore the requester's own active-request
        # marker when judging idleness — that marker should not block the
        # very restart it asked for (#1561).
        requester_request_id = (
            getattr(self.agent, "_current_request_id", "") or ""
        )
        # Capture the chat session this request was filed from so the
        # post-restart wake lands in the SAME window (#1809, #2928). The
        # lifecycle accessor proves the calling task owns the live turn before
        # exposing its effective session. Reading the agent-global
        # ``_active_session_id`` directly can cross-wire unattended work into a
        # concurrent chat, while the logging ContextVar only covers an optional
        # query/header value and is not the turn's routing authority.
        # CLI/system/session-less requests remain explicitly unbound.
        origin_session_id = self._turn_session_id() or ""
        try:
            req = await insert_request(
                self._db,
                requested_by_agent=str(agent_id),
                reason=reason.strip(),
                urgency=urgency,
                policy=policy,
                desired_window=desired_window,
                operation=operation,
                update_repo_path=update_repo_path,
                update_target_ref=update_target_ref,
                update_profile=(
                    update_profile if operation == "update_then_restart" else ""
                ),
                update_allow_migrations=bool(allow_migrations),
                requester_request_id=str(requester_request_id),
                origin_session_id=origin_session_id,
                delegation_id=delegation_id,
                allow_agent_request=agent_request,
            )
        except (RestartAuthorityError, TransactionError) as error:
            authority_error = (
                error.__cause__
                if isinstance(error, TransactionError)
                and isinstance(error.__cause__, RestartAuthorityError)
                else error
            )
            if not isinstance(authority_error, RestartAuthorityError):
                raise
            return ToolResult.failed(
                str(authority_error),
                data={"created": False, "authority": "required"},
            )
        logger.info(
            "Restart request filed: id=%s op=%s urgency=%s policy=%s "
            "profile=%s ref=%s reason=%s",
            req.id, operation, urgency, policy, req.update_profile,
            req.update_target_ref, reason[:80],
        )
        # Surface the filed request as a chat-visible status event so the
        # Sovereign sees it without relying on agent prose (#1551).
        await self._emit_status_event(req, state="pending")
        return ToolResult.ok(
            confirmation=(
                f"Filed {operation} request {req.id} ({urgency}, {policy})"
            ),
            data={"created": True, "request": req.to_public_dict()},
        )

    @tool(
        name="list_restart_requests",
        description=(
            "List restart requests filed by this agent, newest first, one "
            "page at a time: the newest 20 by default, at most 100 per call "
            "(limit); pass offset (how many newer rows to skip) to page "
            "further back. Other agents' requests are never visible. Filter by "
            "status, one of pending|approved|updating|executing|completed|"
            "rejected|refused|canceled; omit it, or pass 'all', for every "
            "status. refused means the restart would have booted agents into "
            "constitution Safe Mode, or onto code that requires an offline "
            "migration an agent database has not had (only an operator can "
            "run it); status_reason names them. An unknown status, or a "
            "limit outside 1-100, is rejected with the valid values rather "
            "than silently returning no rows.\n\n"
            "Each row is a summary, with reason and status_reason cut at 500 "
            "characters. For one request's full row (the whole text, its "
            "update log, and constitution_checks: each check the gate ran, "
            "passed or refused, with every agent's anchored and governing "
            "hash), call get_restart_request with its id.\n\n"
            "Returns: data={count: int, total: int, limit: int, offset: int, "
            "requests: [{id, status, operation, reason, urgency, policy, "
            "requested_at, completed_at, status_reason}, ...]}. count is the "
            "rows returned; total is every row the filter matches."
        ),
        category=ToolCategory.DATA_ACCESS,
        command_prefix="!restart list",
    )
    async def list_restart_requests(
        self,
        status: str = "",
        limit: int = RESTART_LIST_DEFAULT_LIMIT,
        offset: int = 0,
    ) -> ToolResult:
        """List this agent's restart requests, newest first.

        ``status`` comes first because the chat command binds by position:
        ``!restart list [status] [limit] [offset]``.

        Args:
            status: Only requests in this status; empty or 'all' for every status.
            limit: The most requests to return, 1-100 (default 20).
            offset: How many newer requests to skip before this page (default 0).
        """
        empty_page = {"count": 0, "total": 0, "requests": []}
        if self._db is None:
            return ToolResult.failed(
                "Restart coordinator storage unavailable", data=empty_page,
            )
        # ``bool`` is an ``int``; ``True`` is not a page size or a position.
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= RESTART_LIST_MAX_LIMIT
        ):
            return ToolResult.failed(
                f"limit must be an integer from 1 to {RESTART_LIST_MAX_LIMIT}; "
                f"got {limit!r}. For one request's full row, use "
                "get_restart_request.",
                data=empty_page,
            )
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            return ToolResult.failed(
                f"offset must be an integer of 0 or more; got {offset!r}",
                data=empty_page,
            )
        status_filter = _normalize_choice(status, _STATUS_ALIASES)
        if status_filter == _ALL_STATUSES:
            status_filter = ""
        if status_filter and status_filter not in KNOWN_STATUSES:
            return ToolResult.failed(
                f"status must be one of {sorted(KNOWN_STATUSES)}, or "
                f"{_ALL_STATUSES!r}; got {status!r}",
                data=empty_page,
            )
        requester = self._agent_requester_id()
        if requester is None:
            return ToolResult.failed(
                "Restart request access requires this agent's durable identity",
                data=empty_page,
            )
        total = await count_requests(
            self._db,
            status=(status_filter or None),
            agent_id=requester,
        )
        # An offset at or past the last row is an empty page, decided here:
        # handed to the query, a large enough offset overflows the database
        # integer and the error carries the raw SQL.
        rows = (
            await list_requests(
                self._db,
                status=(status_filter or None),
                agent_id=requester,
                limit=limit,
                offset=offset,
            )
            if offset < total
            else []
        )
        return ToolResult.ok(
            confirmation=(
                f"{len(rows)} of {total} restart request(s), newest first"
                + (f", after the newest {offset}" if offset else "")
            ),
            data={
                "count": len(rows),
                "total": total,
                "limit": limit,
                "offset": offset,
                "requests": [r.to_summary_dict() for r in rows],
            },
        )

    @tool(
        name="get_restart_request",
        description=(
            "Read one restart request filed by this agent, whole: what "
            "list_restart_requests summarizes, plus the operation and its "
            "update bounds, the update log (update), the post-restart wake's "
            "delivery record, and constitution_checks: each check the "
            "constitution adoption gate ran, passed or refused, with every "
            "agent's anchored and governing hash. Another agent's request "
            "reads as unavailable, exactly like one that does not exist. "
            "Pass request_id from data.request.id of request_restart, or "
            "data.requests[].id of list_restart_requests.\n\n"
            "Returns: data={request: <public dict>}."
        ),
        category=ToolCategory.DATA_ACCESS,
        command_prefix="!restart get",
    )
    async def get_restart_request(self, request_id: str) -> ToolResult:
        """Read one of this agent's restart requests in full.

        Args:
            request_id: The request's id.
        """
        if self._db is None:
            return ToolResult.failed(
                "Restart coordinator storage unavailable",
                data={"request": None},
            )
        normalized = (request_id or "").strip()
        if not normalized:
            return ToolResult.failed(
                "request_id is required", data={"request": None},
            )
        requester = self._agent_requester_id()
        if requester is None:
            return ToolResult.failed(
                "Restart request access requires this agent's durable identity",
                data={"request": None},
            )
        row = await get_request_for_agent(self._db, normalized, requester)
        if row is None:
            return ToolResult.failed(
                "Restart request is unavailable or not authorized",
                data={"request": None},
            )
        return ToolResult.ok(
            confirmation=f"Restart request {row.id}: {row.status}",
            data={"request": row.to_public_dict()},
        )

    @tool(
        name="list_restart_status_events",
        description=(
            "List this agent's recent restart_status lifecycle events for "
            "chat-history reload and its pre-turn snapshot. Other agents' "
            "events are never visible. Newest "
            "first; uses the typed event records persisted alongside "
            "each SSE emit (#1562)."
        ),
        category=ToolCategory.DATA_ACCESS,
        command_prefix="!restart events",
    )
    async def list_restart_status_events(
        self, limit: int = 100, since: str = "",
    ) -> ToolResult:
        if self._db is None:
            return ToolResult.failed(
                "Restart coordinator storage unavailable",
                data={"events": []},
            )
        try:
            limit_int = int(limit)
        except (TypeError, ValueError):
            limit_int = 100
        limit_int = max(1, min(1000, limit_int))
        requester = self._agent_requester_id()
        if requester is None:
            return ToolResult.failed(
                "Restart event access requires this agent's durable identity",
                data={"count": 0, "events": []},
            )
        rows = await list_recent_events_for_history(
            self._db,
            limit=limit_int,
            since=(since.strip() or None),
            agent_id=requester,
        )
        return ToolResult.ok(
            confirmation=f"{len(rows)} restart status event(s)",
            data={
                "count": len(rows),
                "events": [e.to_public_dict() for e in rows],
            },
        )

    @tool(
        name="acknowledge_restart_escalation",
        description=(
            "Explicitly re-authorize and acknowledge the bounded host-wide "
            "escalation policy for one pending restart request filed by this "
            "agent and migrated from an older release. Requests filed by "
            "another agent cannot be acknowledged. Sovereign-key authority "
            "is required. This is required once for legacy rows before a continuous busy "
            "deferral may override fleet quiescence. Pass request_id from "
            "list_restart_requests."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!restart acknowledge-escalation",
    )
    async def acknowledge_restart_escalation(self, request_id: str) -> ToolResult:
        if self._db is None:
            return ToolResult.failed(
                "Restart coordinator storage unavailable",
                data={"acknowledged": False},
            )
        normalized = (request_id or "").strip()
        if not normalized:
            return ToolResult.failed(
                "request_id is required",
                data={"acknowledged": False},
            )
        requester = self._agent_requester_id()
        if requester is None:
            return ToolResult.failed(
                "Restart request access requires this agent's durable identity",
                data={"acknowledged": False, "request_id": normalized},
            )
        try:
            require_restart_request_authority()
            acknowledged = await acknowledge_escalation(
                self._db,
                normalized,
                requested_by_agent=requester,
            )
        except RestartAuthorityError as error:
            return ToolResult.failed(
                str(error),
                data={
                    "acknowledged": False,
                    "request_id": normalized,
                    "authority": "required",
                },
            )
        except TransactionError as error:
            from kestrel_sovereign.execution_custody import is_execution_control_error
            if is_execution_control_error(error):
                raise
            return ToolResult.failed(
                "Restart authority acknowledgement did not commit atomically",
                data={
                    "acknowledged": False,
                    "request_id": normalized,
                },
            )
        if not acknowledged:
            row = await get_request_for_agent(self._db, normalized, requester)
            if row is not None and row.status not in PENDING_STATES:
                return ToolResult.failed(
                    f"Cannot acknowledge a request in state {row.status!r}",
                    data={
                        "acknowledged": False,
                        "request_id": normalized,
                        "current_status": row.status,
                    },
                )
            return ToolResult.failed(
                "Restart request is unavailable or not authorized",
                data={"acknowledged": False, "request_id": normalized},
            )
        return ToolResult.ok(
            confirmation=f"Acknowledged bounded escalation for {normalized}",
            data={"acknowledged": True, "request_id": normalized},
        )

    @tool(
        name="cancel_restart_request",
        description=(
            "Cancel this agent's still-pending restart request (status "
            "pending or approved). Another agent's request cannot be "
            "canceled. Rows already updating/executing/completed/rejected/"
            "refused/canceled cannot be canceled. Pass request_id from "
            "data.request.id of request_restart (or data.requests[].id of "
            "list_restart_requests).\n\n"
            "Returns: data={canceled: bool, request_id: str} (plus "
            "current_status when the cancel is refused)."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!restart cancel",
    )
    async def cancel_restart_request(
        self, request_id: str, reason: str = "",
    ) -> ToolResult:
        if self._db is None:
            return ToolResult.failed(
                "Restart coordinator storage unavailable",
                data={"canceled": False},
            )
        if not request_id or not request_id.strip():
            return ToolResult.failed(
                "request_id is required",
                data={"canceled": False},
            )
        normalized = request_id.strip()
        requester = self._agent_requester_id()
        if requester is None:
            return ToolResult.failed(
                "Restart request access requires this agent's durable identity",
                data={"canceled": False, "request_id": normalized},
            )
        ok = await cancel_request_if_owned(
            self._db,
            normalized,
            requested_by_agent=requester,
            status_reason=(reason.strip() or "canceled by agent"),
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        if not ok:
            # A scoped re-read may explain an owned lifecycle race. Missing and
            # foreign rows intentionally share one public result.
            fresh = await get_request_for_agent(self._db, normalized, requester)
            if fresh is None:
                return ToolResult.failed(
                    "Restart request is unavailable or not authorized",
                    data={"canceled": False, "request_id": normalized},
                )
            current = fresh.status
            return ToolResult.failed(
                f"Race: request transitioned to {current!r} before "
                f"cancel landed",
                data={
                    "canceled": False,
                    "request_id": normalized,
                    "current_status": current,
                },
            )
        row = await get_request_for_agent(self._db, normalized, requester)
        if row is None or row.status != "canceled":
            raise RuntimeError(
                "Canceled restart request did not remain durably visible"
            )
        await self._emit_status_event(
            row, state="canceled",
            status_reason=(reason.strip() or "canceled by agent"),
        )
        return ToolResult.ok(
            confirmation=f"Canceled restart request {normalized}",
            data={"canceled": True, "request_id": normalized},
        )

    def _agent_requester_id(self) -> Optional[str]:
        """Return the trusted durable principal bound to this feature instance,
        or ``None`` when the agent has no durable identity.

        The same guard as every other self-scoped read in this feature
        (#3251); the readers that call this already treat ``None`` as
        "no requester", so the refusal keeps that shape.
        """
        try:
            return self._scoped_agent_did()
        except AgentIdentityUnavailable:
            return None

    @tool(
        name=_COORDINATOR_TOOL_NAME,
        description=(
            "ACTION cron task — scan restart_requests, run safety "
            "checks, and execute pending requests by spawning a "
            "detached restart subprocess. No LLM cost."
        ),
        category=ToolCategory.SYSTEM,
        command_prefix="!restart coordinator",
    )
    async def restart_coordinator(self) -> ToolResult:
        if self._db is None:
            return ToolResult.failed(
                "Restart coordinator storage unavailable",
                data={"executed": False, "pending": 0},
            )

        # Retry backstop (#1796): re-sweep any ``executing`` row whose
        # post-restart wake was not delivered on the init sweep (or whose
        # supervising ack task was lost to a later restart). The init
        # sweep alone leaves such a row stranded until the NEXT reboot;
        # re-running it here makes an undelivered wake retry on the normal
        # 1/min cron cadence. The in-flight guard + signal coalescing keep
        # this from re-waking a row whose turn is already running.
        await self._reap_post_restart_rows()

        # Recover rows this process crossed into ``executing`` whose restart
        # never happened. Without this the sweep only ever scans pending rows,
        # ``cancel_restart_request`` refuses executing ones, and the row has
        # no path back at all (#2667).
        await self._reconcile_stranded_executing_rows()

        pending = await list_requests(self._db, status="pending")
        approved = await list_requests(self._db, status="approved")
        candidates = pending + approved
        if not candidates:
            return ToolResult.ok(
                confirmation="No pending restart requests",
                data={"executed": False, "pending": 0},
            )

        # Highest-urgency / earliest-requested wins.
        urgency_rank = {
            "critical": 0, "high": 1, "normal": 2, "low": 3,
        }
        candidates.sort(
            key=lambda r: (
                urgency_rank.get(r.urgency, 4), r.requested_at,
            )
        )

        executed: List[Dict[str, Any]] = []
        deferred: List[Dict[str, Any]] = []
        refused: List[Dict[str, Any]] = []
        # Shared by every request below, so the tick waits at most once.
        settle = _IdleSettleBudget()
        for req in candidates:
            # Reject unsigned legacy, forged, tampered, or key-revoked rows
            # before policy/safety can defer them indefinitely. This is the
            # explicit legacy migration policy: no automatic authority
            # backfill and no inference from historical approval state. The
            # sovereign acknowledgement tool is the only re-authorization door.
            if await self._reject_invalid_authority(
                req,
                expected_current_status=req.status,
            ):
                continue
            req, decision = await self._evaluate_and_track_safety(
                req, settle=settle,
            )
            if not decision["safe"]:
                if decision.get("deferable", True):
                    deferred.append({
                        "request_id": req.id,
                        "reason": decision["reason"],
                        "request_age_seconds": decision.get("request_age_seconds"),
                        "deferral_age_seconds": decision.get("deferral_age_seconds"),
                        "blocker": decision.get("blocker"),
                    })
                    if decision.get("lost_race"):
                        continue
                    # Surface the deferred attempt + its reason (#1551).
                    await self._emit_status_event(
                        req, state="pending",
                        deferral_reason=decision["reason"],
                        blocker=decision.get("blocker"),
                        request_age_seconds=decision.get("request_age_seconds"),
                        deferral_age_seconds=decision.get("deferral_age_seconds"),
                    )
                    continue
                # Hard reject.
                rejected = await update_status(
                    self._db, req.id,
                    status="rejected",
                    status_reason=decision["reason"],
                    completed_at=datetime.now(timezone.utc).isoformat(),
                    expected_current_status=req.status,
                    expected_authority_signature=req.authority_signature,
                )
                if rejected:
                    await self._emit_status_event(
                        req, state="rejected", status_reason=decision["reason"],
                    )
                continue

            # A plain restart boots the installed code. If an agent is not
            # anchored to the constitution that code governs by, the restart
            # would put it in constitution Safe Mode (#3517): refuse,
            # terminally and with the agents named, before claiming. An
            # update_then_restart is judged by its update instead: after the
            # fetch, against the revision it is about to check out, and once
            # installed, against what it installed. Either way the check is
            # recorded before the request is refused or dispatched (#3522).
            if req.operation != "update_then_restart":
                check, refusal = await self._check_constitution_adoption(
                    stage=_INSTALLED_CODE_CHECK,
                )
                try:
                    await self._record_constitution_checks(req, [check])
                except _ConstitutionChecksUnrecorded as exc:
                    reason = f"{exc}; left retryable"
                    await self._leave_retryable_unrecorded(req, reason)
                    deferred.append({"request_id": req.id, "reason": reason})
                    continue
                if refusal is not None:
                    if await self._refuse_restart(req, refusal):
                        refused.append({"request_id": req.id, "reason": refusal})
                    continue
                # Nor may it boot code that requires an offline migration an
                # agent database has not had (#3832): that agent would refuse
                # to start, and only an operator can migrate it.
                _, refusal = await self._check_offline_migrations(
                    stage=_INSTALLED_CODE_CHECK,
                )
                if refusal is not None:
                    if await self._refuse_restart(req, refusal):
                        refused.append({"request_id": req.id, "reason": refusal})
                    continue

            # Safety checks can await fleet state. Re-verify immediately before
            # crossing into update/execution so key rotation during that wait
            # revokes the request before any host mutation begins.
            if await self._reject_invalid_authority(
                req,
                expected_current_status=req.status,
            ):
                continue

            # Move out of the pending state BEFORE doing work. A plain
            # restart goes straight to ``executing`` (the spawn window is
            # milliseconds). An ``update_then_restart`` first goes to
            # ``updating`` — the git fetch/checkout + ``uv sync`` can take
            # minutes, and a row in ``updating`` must NOT be mistaken by
            # the post-restart sweep for a completed restart if the host
            # reboots for an unrelated reason mid-update. Only once the
            # update is done do we move to ``executing`` (right before the
            # spawn), so the sweep's "executing → completed" wake fires
            # only for restarts we actually performed.
            initial_state = (
                "updating" if req.operation == "update_then_restart"
                else "executing"
            )
            if initial_state == "executing":
                # Record BEFORE the transition commits. ``update_status``
                # awaits, so recording after it leaves a window where the row
                # is durably ``executing`` under this boot id with no entry
                # here — and ``_reconcile_stranded_executing_rows`` treats
                # exactly that as an orphan and resets a dispatch that is
                # very much alive. Popped again below if the transition loses
                # its race.
                self._executing_since[req.id] = time.monotonic()
            claim_result = await claim_request_for_execution(
                self._db,
                req,
                status=initial_state,
                status_reason=(
                    "running update profile before restart"
                    if initial_state == "updating"
                    else "dispatched to detached restart subprocess"
                ),
                # Stamp the live process only when crossing straight to
                # ``executing`` (#1796); an ``updating`` row has not yet
                # reached the restart, so it carries no boot stamp.
                executing_boot_id=(
                    _PROCESS_BOOT_ID if initial_state == "executing" else None
                ),
            )
            if claim_result != "claimed":
                if initial_state == "executing":
                    self._executing_since.pop(req.id, None)
                if claim_result in {"consumed", "invalid"}:
                    replay_reason = (
                        "restart authority lifecycle generation was already "
                        "consumed; refusing replay"
                        if claim_result == "consumed"
                        else "restart authority issuance is absent or does not "
                        "match the signed lifecycle generation; refusing execution"
                    )
                    rejected = await update_status(
                        self._db,
                        req.id,
                        status="rejected",
                        status_reason=replay_reason,
                        completed_at=datetime.now(timezone.utc).isoformat(),
                        expected_current_status=req.status,
                        expected_authority_signature=req.authority_signature,
                    )
                    if rejected:
                        req.status = "rejected"
                        await self._emit_status_event(
                            req,
                            state="rejected",
                            status_reason=replay_reason,
                        )
                    continue
                deferred.append({
                    "request_id": req.id,
                    "reason": (
                        "invalid restart authority"
                        if claim_result == "invalid"
                        else "lost race against another transition"
                    ),
                })
                continue
            req.status = initial_state

            if decision.get("escalated"):
                await self._emit_status_event(
                    req,
                    state="escalated",
                    deferral_reason=decision["reason"],
                    blocker=decision.get("blocker"),
                    request_age_seconds=decision.get("request_age_seconds"),
                    deferral_age_seconds=decision.get("deferral_age_seconds"),
                    escalated=True,
                )

            # Surface the transition out of pending — ``updating`` (update
            # profile running) or ``executing`` (restart dispatched) (#1551).
            await self._emit_status_event(req, state=initial_state)

            # update_then_restart: run the allowlisted update profile
            # against the local checkout BEFORE restarting. A failure
            # here records the audit log and decides retryable vs
            # terminal; only a clean update proceeds to the spawn.
            if req.operation == "update_then_restart":
                # The transition and status event both await external work.
                # Re-verify at the actual mutation boundary so key rotation
                # during either await revokes the update as well as restart.
                if await self._reject_invalid_authority(
                    req,
                    expected_current_status="updating",
                ):
                    continue
                handled = await self._handle_update_then_restart(req)
                if handled is not None:
                    # Deferred (retryable), or rejected/refused (terminal).
                    # Reflect the post-update outcome the helper landed
                    # the row on — fetch the fresh status so a rejected
                    # update reads as rejected, a retryable one as a
                    # deferred pending (#1551).
                    fresh = await get_request(self._db, req.id)
                    if fresh is not None and fresh.status == "refused":
                        refused.append(
                            {"request_id": req.id, "reason": fresh.status_reason}
                        )
                    else:
                        deferred.append(handled)
                    if fresh is not None:
                        if fresh.status in {"rejected", "refused"}:
                            await self._emit_status_event(
                                fresh, state=fresh.status,
                                status_reason=fresh.status_reason,
                            )
                        else:
                            await self._emit_status_event(
                                fresh, state=fresh.status,
                                deferral_reason=handled.get("reason", ""),
                            )
                    continue
                # The update is the longest awaited mutation in this path.
                # Recheck the seal before any safety-state write: if the key
                # rotated, trying to reseal a new deferral timestamp would
                # lose its CAS and strand the row in ``updating`` forever.
                if await self._reject_invalid_authority(
                    req,
                    expected_current_status="updating",
                ):
                    continue
                # Re-run the safety gate before the restart now that the
                # (possibly slow) update has completed. The update has
                # outlasted any settle bound, and this is the check that
                # decides the restart, so it gets a wait of its own.
                req, decision = await self._evaluate_and_track_safety(
                    req, settle=_IdleSettleBudget(),
                )
                if not decision["safe"]:
                    if decision.get("lost_race"):
                        deferred.append({
                            "request_id": req.id,
                            "reason": decision["reason"],
                        })
                        continue
                    moved = await update_status(
                        self._db, req.id,
                        status="pending",
                        status_reason=(
                            "update succeeded but agent became unsafe to "
                            f"restart: {decision['reason']}"
                        ),
                        expected_current_status="updating",
                        expected_authority_signature=req.authority_signature,
                    )
                    if not moved:
                        await self._recover_failed_restart_dispatch(
                            req.id,
                            reason=(
                                "update succeeded but post-update safety "
                                "deferral could not be committed"
                            ),
                            active_status="updating",
                            authority_context="post-update safety deferral",
                        )
                        deferred.append({
                            "request_id": req.id,
                            "reason": "lost race after update safety check",
                        })
                        continue
                    deferred.append({
                        "request_id": req.id,
                        "reason": (
                            "update ok; restart deferred — "
                            f"{decision['reason']}"
                        ),
                        "request_age_seconds": decision.get("request_age_seconds"),
                        "deferral_age_seconds": decision.get("deferral_age_seconds"),
                        "blocker": decision.get("blocker"),
                    })
                    await self._emit_status_event(
                        req, state="pending",
                        deferral_reason=(
                            "update ok; restart deferred — "
                            f"{decision['reason']}"
                        ),
                        blocker=decision.get("blocker"),
                        request_age_seconds=decision.get("request_age_seconds"),
                        deferral_age_seconds=decision.get("deferral_age_seconds"),
                    )
                    continue
                # Update done and still safe — NOW cross into ``executing``
                # right before the spawn so the post-restart sweep
                # recognizes the restart we are about to perform.
                # Recorded before the write for the same reason as the
                # straight-to-executing path above.
                self._executing_since[req.id] = time.monotonic()
                moved = await update_status(
                    self._db, req.id,
                    status="executing",
                    status_reason="update complete; dispatching restart",
                    expected_current_status="updating",
                    expected_authority_signature=req.authority_signature,
                    executing_boot_id=_PROCESS_BOOT_ID,
                )
                if not moved:
                    self._executing_since.pop(req.id, None)
                    deferred.append({
                        "request_id": req.id,
                        "reason": "lost race after update before restart",
                    })
                    continue
                req.status = "executing"
                if decision.get("escalated"):
                    await self._emit_status_event(
                        req,
                        state="escalated",
                        deferral_reason=decision["reason"],
                        blocker=decision.get("blocker"),
                        request_age_seconds=decision.get("request_age_seconds"),
                        deferral_age_seconds=decision.get("deferral_age_seconds"),
                        escalated=True,
                    )
                await self._emit_status_event(req, state="executing")

            # Re-verify at the actual restart boundary. This catches key
            # rotation/revocation during safety waits or a long update and
            # prevents a check/use split from turning stale evidence into a
            # fleet-wide process interruption.
            if await self._reject_invalid_authority(
                req,
                expected_current_status="executing",
            ):
                self._executing_since.pop(req.id, None)
                continue

            try:
                proc = self._spawn_restart_subprocess()
            except Exception as e:
                logger.error(
                    "restart_coordinator: spawn failed: %s", e,
                )
                await self._recover_failed_restart_dispatch(
                    req.id,
                    reason=f"spawn failed: {e}",
                )
                continue

            # Popen returning does not mean the restart happened. Watch the
            # child in the background: if we are still alive after the grace
            # window and it is not, the row must NOT be left ``executing`` — a
            # later unrelated restart would find a prior-boot executing row
            # and terminalize it as "completed", reporting a restart that
            # never occurred (#2667).
            self._arm_restart_dispatch_watch(proc, req.id)

            executed.append({"request_id": req.id})
            # Only execute one per poll — the host process is about
            # to die. Anything else in the queue is the next boot's
            # problem.
            break

        return ToolResult.ok(
            confirmation=(
                f"restart_coordinator: pending={len(candidates)} "
                f"executed={len(executed)} deferred={len(deferred)} "
                f"refused={len(refused)}"
            ),
            data={
                "pending": len(candidates),
                "executed": executed,
                "deferred": deferred,
                "refused": refused,
            },
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _check_constitution_adoption(
        self, *, stage: str, repo_path: str = "", revision: str = "",
    ) -> tuple[Dict[str, Any], Optional[str]]:
        """Whether restarting now would boot agents into constitution Safe Mode.

        The deploy gate ``kestrel restart`` and ``kestrel update`` run
        (#3517), against the code the spawned ``kestrel restart`` will boot,
        for every local agent. Same project resolution as that child, which
        inherits this process's working directory and environment. Returns
        the check as the request records it (``stage`` names it, and every
        agent's anchored and governing hash is in it, #3522), and the
        terminal refusal reason, or None when the restart is safe.

        With ``revision``, nothing is installed yet: what checking out
        ``revision`` of ``repo_path`` would leave at each governing path is
        judged by this process's resolver. Without it, the installed code is
        judged in a fresh interpreter. This host imported
        ``kestrel_sovereign`` when it booted, and an update since may have
        changed how the governing bytes are rendered, which only the
        installed code can say.

        A gate that cannot work out what the code would govern by refuses
        too; an agent cannot override it — the operator restarts by hand with
        ``kestrel restart --allow-constitution-safe-mode``.
        """
        from kestrel_sovereign.constitution_adoption import (
            ConstitutionAdoptionError,
            check_constitution_adoption,
            check_installed_constitution_adoption,
            check_record,
            deployed_content_at,
            refusal_reason,
            unverified_lines,
        )
        from kestrel_sovereign.paths import project_dir

        def _check():
            if not revision:
                return check_installed_constitution_adoption(project_dir())
            return check_constitution_adoption(
                project_dir(),
                deployed_content=deployed_content_at(repo_path, revision),
                code_label=f"{revision} of {repo_path}",
            )

        checked = {
            "stage": stage,
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            check = await asyncio.to_thread(_check)
        except ConstitutionAdoptionError as exc:
            return {**checked, **check_record(None, error=str(exc))}, (
                "constitution adoption could not be verified, so the restart "
                f"is refused: {exc}"
            )
        for line in unverified_lines(check):
            logger.warning("restart_coordinator: %s", line.strip())
        record = {**checked, **check_record(check)}
        if check.safe:
            return record, None
        return record, refusal_reason(check)

    async def _check_offline_migrations(
        self, *, stage: str, repo_path: str = "", revision: str = "",
    ) -> tuple[Dict[str, Any], Optional[str]]:
        """Whether restarting now would boot code an agent database cannot start under.

        The offline migration gate ``kestrel update`` and ``kestrel restart``
        run (#3832), for every local agent: the code to boot declares the
        offline migrations it requires, and each agent database is asked,
        read-only, whether they are done. Returns the check as the update log
        records it (``stage`` names it), and the terminal refusal reason, or
        None when the restart is safe.

        With ``revision``, nothing is installed yet: the declarations are read
        from ``revision`` of ``repo_path`` with git. Without it, the installed
        code is judged. Either way the probes run in a fresh interpreter.

        A gate that cannot establish what the code requires refuses too, and
        an agent cannot override it: an agent must never deploy itself into a
        state only an operator's migration can recover.
        """
        from kestrel_sovereign.offline_migrations import (
            OfflineMigrationError,
            check_offline_migrations,
            check_record,
            check_revision_offline_migrations,
            refusal_reason,
        )
        from kestrel_sovereign.paths import project_dir

        def _check():
            if not revision:
                return check_offline_migrations(project_dir())
            return check_revision_offline_migrations(
                project_dir(),
                repo_path,
                revision,
                code_label=f"{revision} of {repo_path}",
            )

        checked = {
            "stage": stage,
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            check = await asyncio.to_thread(_check)
        except OfflineMigrationError as exc:
            return {**checked, **check_record(None, error=str(exc))}, (
                "offline migrations could not be verified, so the restart is "
                f"refused: {exc}"
            )
        record = {**checked, **check_record(check)}
        if check.safe:
            return record, None
        return record, refusal_reason(check)

    async def _record_constitution_checks(
        self, req, checks: List[Dict[str, Any]],
    ) -> None:
        """Record the adoption checks of this attempt on the request (#3522).

        Replaces the previous attempt's checks. Once they are recorded,
        ``req`` carries them too, so the status events emitted from it report
        what the gate compared.

        Raises:
            _ConstitutionChecksUnrecorded: The write failed or matched no row.
                The caller must not refuse or dispatch the request on checks
                it could not record; it leaves the request retryable instead.
        """
        recorded = json.dumps(checks)
        try:
            landed = await record_constitution_checks(self._db, req.id, recorded)
        except Exception as e:
            # Whatever the storage backend raised: none of it may let a
            # restart run without its evidence.
            raise _ConstitutionChecksUnrecorded(
                f"the constitution adoption checks could not be recorded on "
                f"the request ({type(e).__name__}: {e})"
            ) from e
        if not landed:
            raise _ConstitutionChecksUnrecorded(
                "the constitution adoption checks could not be recorded on "
                "the request (the write matched no row)"
            )
        req.constitution_checks = recorded

    async def _leave_retryable_unrecorded(self, req, reason: str) -> None:
        """Keep a pending request whose checks went unrecorded in the queue.

        It stays ``pending``/``approved`` with ``reason`` as its status reason,
        and the next coordinator tick runs the gate again and records it
        before anything is dispatched. The reason is written best-effort: the
        storage that refused the checks may refuse it too, and the request is
        not dispatched either way.
        """
        try:
            noted = await update_status(
                self._db, req.id,
                status=req.status,
                status_reason=reason,
                expected_current_status=req.status,
                expected_authority_signature=req.authority_signature,
            )
        except Exception as e:
            logger.warning(
                "restart_coordinator: could not record why %s was left "
                "retryable: %s", req.id, e,
            )
        else:
            if noted:
                req.status_reason = reason
        logger.warning(
            "restart_coordinator: %s not dispatched: %s", req.id, reason,
        )
        # Every deferral is emitted as ``pending``, an ``approved`` row's too,
        # so the request keeps one deferral bubble.
        await self._emit_status_event(
            req, state="pending", deferral_reason=reason,
        )

    async def _refuse_restart(self, req, reason: str) -> bool:
        """Terminally refuse a pending request a deploy gate stopped.

        The constitution adoption gate (#3517) or the offline migration gate
        (#3832).
        """
        refused = await update_status(
            self._db, req.id,
            status="refused",
            status_reason=reason,
            completed_at=datetime.now(timezone.utc).isoformat(),
            expected_current_status=req.status,
            expected_authority_signature=req.authority_signature,
        )
        if refused:
            logger.warning(
                "restart_coordinator: refused restart request %s: %s",
                req.id, reason,
            )
            req.status = "refused"
            await self._emit_status_event(
                req, state="refused", status_reason=reason,
            )
        return refused

    async def _reject_invalid_authority(
        self,
        req,
        *,
        expected_current_status: str,
    ) -> bool:
        """Stop processing unless the exact durable sovereign seal is current.

        Safety-state writes reseal a row without changing its lifecycle status.
        Re-reading only to verify the stale caller object therefore leaves a
        check/use gap: another coordinator can clear or start a deferral clock
        after safety evaluation and before execution.  A changed, valid seal is
        not rejected; pending work is deferred for a fresh evaluation, while a
        row already crossed into a mutation state is returned to ``pending``.
        """

        fresh = await get_request(self._db, req.id)
        if fresh is None or fresh.status != expected_current_status:
            return True

        verified, reason = await verify_restart_authority_at_use(self._db, fresh)
        if verified:
            if fresh.authority_signature == req.authority_signature:
                return False
            if expected_current_status not in PENDING_STATES:
                recovered = await update_status(
                    self._db,
                    fresh.id,
                    status="pending",
                    status_reason=(
                        "signed safety state changed during restart dispatch; "
                        "returned to pending for reevaluation"
                    ),
                    expected_current_status=expected_current_status,
                    expected_authority_signature=fresh.authority_signature,
                )
                if recovered:
                    fresh.status = "pending"
                    await self._emit_status_event(
                        fresh,
                        state="pending",
                        deferral_reason=(
                            "signed safety state changed during restart dispatch; "
                            "reevaluating"
                        ),
                    )
            return True
        landed = await update_status(
            self._db,
            fresh.id,
            status="rejected",
            status_reason=f"authority denied: {reason}",
            completed_at=datetime.now(timezone.utc).isoformat(),
            expected_current_status=expected_current_status,
            expected_authority_signature=fresh.authority_signature,
        )
        if landed:
            rejected = await get_request(self._db, fresh.id)
            await self._emit_status_event(
                rejected or fresh,
                state="rejected",
                status_reason=f"authority denied: {reason}",
            )
        return True

    async def _recover_failed_restart_dispatch(
        self,
        request_id: str,
        *,
        reason: str,
        active_status: str = "executing",
        authority_context: str = "failed restart dispatch",
        emit_status: bool = True,
    ) -> Optional[str]:
        """Make a demonstrably failed dispatch retryable or terminal.

        An active mutation request owns a one-shot retry capability. If its
        sovereign seal was revoked while the host mutation was in flight,
        rotating that capability back to ``pending`` must fail. Leaving the
        row active would strand it outside both polling and cancel
        surfaces, so invalid or missing retry authority is terminalized with
        exact evidence instead.
        """

        current = await get_request(self._db, request_id)
        if current is None or current.status != active_status:
            return None

        verified, authority_reason = await verify_restart_authority_at_use(
            self._db, current
        )
        if verified:
            moved = await update_status(
                self._db,
                request_id,
                status="pending",
                status_reason=reason,
                expected_current_status=active_status,
                expected_authority_signature=current.authority_signature,
            )
            if moved:
                self._executing_since.pop(request_id, None)
                current.status = "pending"
                if emit_status:
                    await self._emit_status_event(
                        current,
                        state="pending",
                        deferral_reason=reason,
                    )
                return "pending"

            # The verification/update boundary may itself cross a sovereign
            # key rotation. Re-read before deciding whether this was a benign
            # concurrent state transition or revoked authority.
            current = await get_request(self._db, request_id)
            if current is None or current.status != active_status:
                return None
            verified, authority_reason = await verify_restart_authority_at_use(
                self._db, current
            )

        terminal_reason = (
            f"{reason}; authority revoked during {authority_context}: "
            f"{authority_reason}"
            if not verified
            else f"{reason}; no durable retry authority remains"
        )
        moved = await update_status(
            self._db,
            request_id,
            status="rejected",
            status_reason=terminal_reason,
            completed_at=datetime.now(timezone.utc).isoformat(),
            expected_current_status=active_status,
            expected_authority_signature=current.authority_signature,
        )
        if not moved:
            return None
        self._executing_since.pop(request_id, None)
        current.status = "rejected"
        if emit_status:
            await self._emit_status_event(
                current,
                state="rejected",
                status_reason=terminal_reason,
            )
        return "rejected"

    async def _emit_status_event(
        self,
        req,
        *,
        state: str,
        deferral_reason: str = "",
        status_reason: str = "",
        blocker: Optional[Dict[str, Any]] = None,
        request_age_seconds: Optional[float] = None,
        deferral_age_seconds: Optional[float] = None,
        escalated: bool = False,
    ) -> None:
        """Surface a chat-visible ``restart_status`` event (#1551).

        Best-effort: a restart is an audited deployment primitive, so
        the Sovereign should see it in chat — but a missing/raising
        ``emit_event`` (headless host, test agent) must never break the
        request lifecycle. Failures are logged at debug and swallowed.

        Every emit is also persisted to ``restart_status_events`` so
        the lifecycle trail survives reload/history navigation, the
        frontend can dedupe by stable ``dedupe_signature``, and the
        agent's pre-turn state block can render restart context as
        non-instructional state (#1562). The persistence is the audit
        primary; the SSE emit is the live-paint side-channel.
        """
        try:
            agent_did = self._scoped_agent_did()
        except AgentIdentityUnavailable:
            logger.warning(
                "restart status event for %s not emitted: agent identity unavailable",
                getattr(req, "id", "?"),
            )
            return
        requested_by_agent = str(
            getattr(req, "requested_by_agent", "") or agent_did
        )
        payload = build_restart_status_event(
            req,
            state=state,
            deferral_reason=deferral_reason,
            status_reason=status_reason,
            agent_did=str(agent_did),
            requested_by_agent_name=self._resolve_requesting_agent_name(
                requested_by_agent
            ),
            blocker=blocker,
            request_age_seconds=request_age_seconds,
            deferral_age_seconds=deferral_age_seconds,
            escalated=escalated,
        )

        # Audit row first. If the persist fails AND a DB is available,
        # skip the SSE emit too — a UI bubble with no durable backing
        # row would reappear differently on reload (codex P2 r1).
        # When no DB is configured at all (headless host, test stub),
        # the SSE emit is still safe because there's no audit promise
        # to break.
        persist_ok = True
        if self._db is not None:
            try:
                await record_status_event(
                    self._db,
                    request_id=str(getattr(req, "id", "")),
                    state=str(state),
                    agent_id=requested_by_agent,
                    payload=payload,
                    operation=str(
                        getattr(req, "operation", "restart_only")
                    ),
                    urgency=str(getattr(req, "urgency", "normal")),
                    policy=str(
                        getattr(req, "policy", "idle_agents_only")
                    ),
                )
            except Exception as e:  # pragma: no cover - defensive
                persist_ok = False
                logger.warning(
                    "restart_status persist failed for %s, skipping "
                    "SSE emit to avoid phantom bubble: %s",
                    getattr(req, "id", "?"), e,
                )

        if not persist_ok:
            return

        emit = getattr(self.agent, "emit_event", None)
        if emit is None:
            return
        try:
            await emit(EVENT_NAME, payload)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(
                "restart_status emit failed for %s: %s",
                getattr(req, "id", "?"), e,
            )

    def _resolve_requesting_agent_name(self, requested_by_agent: str) -> str:
        """Resolve a restart requester DID to a co-hosted agent name."""
        requester_did = str(requested_by_agent or "")
        if not requester_did:
            return ""
        own_name = self._agent_name_if_did_matches(self.agent, requester_did)
        if own_name:
            return own_name
        manager_name = self._agent_manager_name_for_did(requester_did)
        if manager_name:
            return manager_name
        agents = self._resolve_cohosted_agents()
        if not agents:
            return ""
        for agent in agents:
            name = self._agent_name_if_did_matches(agent, requester_did)
            if name:
                return name
        return ""

    @staticmethod
    def _agent_name_if_did_matches(agent: Any, requested_by_agent: str) -> str:
        if str(getattr(agent, "did", "") or "") != requested_by_agent:
            return ""
        for attr in ("name", "_agent_name", "agent_name"):
            name = str(getattr(agent, attr, "") or "")
            if name and name != requested_by_agent:
                return name
        return ""

    def _agent_manager_name_for_did(self, requested_by_agent: str) -> str:
        for attr in ("_agent_manager", "agent_manager"):
            manager = getattr(self.agent, attr, None)
            get_agent_name = getattr(manager, "get_agent_name", None)
            if get_agent_name is None:
                continue
            try:
                name = str(get_agent_name(requested_by_agent) or "")
            except Exception:  # pragma: no cover - defensive
                continue
            if name and name != requested_by_agent:
                return name
        return ""

    async def _evaluate_and_track_safety(
        self, req, *, settle: Optional[_IdleSettleBudget] = None,
    ):
        """Evaluate safety while maintaining the durable busy interval.

        With an unspent ``settle`` budget, a busy check whose every blocker
        is a young scheduler occurrence waits for them once and evaluates
        again before deferring (#3928).
        """

        database_now = await database_clock(self._db)
        decision = self._evaluate_safety(req, database_now=database_now)
        if (
            settle is not None
            and not settle.spent
            and not decision["safe"]
            # Only a busy idle check reports a blocker; ``manual_only`` and an
            # unknown policy never consult idleness, so waiting cannot help.
            and decision.get("blocker") is not None
            and await self._settle_scheduler_occurrences(req)
        ):
            settle.spent = True
            database_now = await database_clock(self._db)
            decision = self._evaluate_safety(req, database_now=database_now)
        if (
            not decision["safe"]
            and decision.get("deferable", True)
            and req.policy == "idle_agents_only"
            and not getattr(req, "first_blocked_at", "")
        ):
            original_status = req.status
            refreshed = await mark_deferral_started(
                self._db,
                req.id,
                expected_current_status=original_status,
            )
            if refreshed is None or refreshed.status != original_status:
                current_status = (
                    refreshed.status if refreshed is not None else "missing"
                )
                return req, {
                    "safe": False,
                    "deferable": True,
                    "lost_race": True,
                    "reason": (
                        "lost race while recording restart deferral: "
                        f"expected {original_status!r}, found {current_status!r}"
                    ),
                    "blocker": None,
                    "request_age_seconds": self._request_age_seconds(
                        req, database_now
                    ),
                    "deferral_age_seconds": self._deferral_age_seconds(
                        req, database_now
                    ),
                }
            req = refreshed
            database_now = await database_clock(self._db)
            decision = self._evaluate_safety(req, database_now=database_now)
        elif (
            decision["safe"]
            and not decision.get("escalated")
            and getattr(req, "first_blocked_at", "")
        ):
            # A genuinely idle observation breaks the continuous-deferral
            # interval. An escalation that proceeds while busy deliberately
            # retains its evidence if dispatch later fails and the row retries.
            cleared = await clear_deferral_started(
                self._db,
                req.id,
                expected_current_status=req.status,
            )
            if cleared is not None:
                # The clear reseals authority evidence. Continue with that
                # exact durable row, never the pre-clear in-memory signature.
                req = cleared
            else:
                refreshed = await get_request(self._db, req.id)
                verified = (
                    (await verify_restart_authority_at_use(self._db, refreshed))[0]
                    if refreshed is not None
                    else False
                )
                if (
                    not verified
                    or refreshed is None
                    or refreshed.status != req.status
                    or refreshed.first_blocked_at
                ):
                    current_status = (
                        refreshed.status if refreshed is not None else "missing"
                    )
                    return req, {
                        "safe": False,
                        "deferable": True,
                        "lost_race": True,
                        "reason": (
                            "lost race while clearing restart deferral: "
                            f"expected {req.status!r}, found "
                            f"{current_status!r}"
                        ),
                        "blocker": None,
                        "request_age_seconds": self._request_age_seconds(
                            req,
                            database_now,
                        ),
                        "deferral_age_seconds": self._deferral_age_seconds(
                            req,
                            database_now,
                        ),
                    }
                req = refreshed
        return req, decision

    def _evaluate_safety(
        self, req, *, database_now: datetime,
    ) -> Dict[str, Any]:
        """Return ``{safe, reason, deferable}`` for one request.

        ``deferable=True`` means "try again next poll"; ``False`` means
        "reject permanently" (e.g. unknown policy — should never
        happen since insert_request gates this, but defensive).
        """
        policy = req.policy
        if policy not in KNOWN_POLICIES:
            return {
                "safe": False,
                "deferable": False,
                "reason": f"unknown policy {policy!r}",
                "blocker": None,
                "request_age_seconds": self._request_age_seconds(
                    req, database_now
                ),
                "deferral_age_seconds": self._deferral_age_seconds(
                    req, database_now
                ),
                "escalated": False,
            }
        if policy == "manual_only":
            return {
                "safe": False,
                "deferable": True,
                "reason": "policy=manual_only; awaiting explicit dispatch",
                "blocker": None,
                "request_age_seconds": self._request_age_seconds(
                    req, database_now
                ),
                "deferral_age_seconds": self._deferral_age_seconds(
                    req, database_now
                ),
                "escalated": False,
            }

        # The dispatched command is ``kestrel restart`` with no agent name, so
        # it stops every agent in this host process. Normal dispatch therefore
        # requires whole-fleet quiescence (#F235). The requesting turn's own
        # marker is still excluded only on its owning agent (#1561).
        idle = self._fleet_idle(**self._idle_exclusions(req))
        request_age = self._request_age_seconds(req, database_now)
        deferral_age = self._deferral_age_seconds(req, database_now)
        if idle["idle"]:
            return {
                "safe": True,
                "deferable": True,
                "reason": "",
                "blocker": None,
                "request_age_seconds": request_age,
                "deferral_age_seconds": deferral_age,
                "escalated": False,
            }

        if policy == "allow_busy_after_timeout":
            if self._request_aged_past_timeout(req, database_now):
                return {
                    "safe": True,
                    "deferable": True,
                    "reason": "timeout policy expired",
                    "blocker": idle.get("blocker"),
                    "request_age_seconds": request_age,
                    "deferral_age_seconds": deferral_age,
                    "escalated": False,
                }
            return {
                "safe": False,
                "deferable": True,
                "reason": (
                    f"host busy ({idle['reason']}); waiting for "
                    f"timeout to elapse"
                ),
                "blocker": idle.get("blocker"),
                "request_age_seconds": request_age,
                "deferral_age_seconds": deferral_age,
                "escalated": False,
            }

        # idle_agents_only
        if (
            deferral_age is not None
            and deferral_age >= MAX_IDLE_ONLY_DEFERRAL_SECONDS
        ):
            if not bool(getattr(req, "escalation_acknowledged", False)):
                return {
                    "safe": False,
                    "deferable": True,
                    "reason": (
                        "idle_agents_only deferral limit reached for a "
                        "pre-upgrade request; explicit escalation "
                        "acknowledgement required"
                    ),
                    "blocker": idle.get("blocker"),
                    "request_age_seconds": request_age,
                    "deferral_age_seconds": deferral_age,
                    "escalated": False,
                }
            return {
                "safe": True,
                "deferable": True,
                "reason": (
                    "idle_agents_only deferral limit reached; escalating with "
                    f"host blocker ({idle['reason']})"
                ),
                "blocker": idle.get("blocker"),
                "request_age_seconds": request_age,
                "deferral_age_seconds": deferral_age,
                "escalated": True,
            }
        return {
            "safe": False,
            "deferable": True,
            "reason": f"host busy ({idle['reason']})",
            "blocker": idle.get("blocker"),
            "request_age_seconds": request_age,
            "deferral_age_seconds": deferral_age,
            "escalated": False,
        }

    def _idle_exclusions(self, req) -> Dict[str, Any]:
        """The requester's own work an idle check for ``req`` does not count.

        The turn that filed the restart (#1561), this coordinator's own
        scheduler occurrence, and the active request that occurrence's tool
        operation registered (#4598). All three are excluded only on the
        requesting agent, each by identity.
        """
        return {
            "ignore_request_id": getattr(req, "requester_request_id", "") or "",
            "ignore_scheduled_task": get_current_scheduler_occurrence_task(
                agent_id=getattr(self.agent, "did", ""),
                task_name=_COORDINATOR_TOOL_NAME,
            ),
            "ignore_scheduled_request_id": current_scheduled_tool_request_id(
                self.agent, tool_name=_COORDINATOR_TOOL_NAME,
            ),
        }

    def _settleable_occurrences(
        self, ignore_request_id: str = "", *, ignore_scheduled_task=None,
        ignore_scheduled_request_id: Optional[str] = None,
    ) -> List[Any]:
        """The blocking tasks a busy idle check may wait out (#3928).

        Empty unless EVERY blocker on every agent is a settleable scheduler
        occurrence (``_is_settleable_occurrence``). An active request,
        dispatcher load, unknown idleness or any other task means the check
        defers without waiting, exactly as before.
        """
        now = time.monotonic()
        pending: List[Any] = []
        for _agent, state, _cohosted in self._fleet_agent_states(
            ignore_request_id, ignore_scheduled_task=ignore_scheduled_task,
            ignore_scheduled_request_id=ignore_scheduled_request_id,
        ):
            if state["idle"]:
                continue
            tasks = state.get("blocking_tasks") or ()
            if not tasks or not all(
                _is_settleable_occurrence(task, now) for task in tasks
            ):
                return []
            pending.extend(tasks)
        return pending

    async def _settle_scheduler_occurrences(self, req) -> bool:
        """Wait for young scheduler occurrences blocking ``req`` (#3928).

        Returns True after waiting, so the caller evaluates once more: the
        occurrences are not exempt, and one still running then defers the
        restart with the usual reason. Returns False at once, without
        waiting, when any blocker is something else.

        The wait polls every ``IDLE_SETTLE_POLL_SECONDS`` for at most
        ``IDLE_SETTLE_SECONDS``. It holds nothing an occurrence needs: no
        lock or database transaction of this feature is open here, and the
        cron source declares no resource lock. The one shared resource is
        the scheduler slot this coordinator's own occurrence occupies, which
        is why an occurrence still queued for a slot is never waited on.
        Execution custody is checked on every wake, so an occurrence whose
        authority was revoked stops waiting there.
        """
        pending = self._settleable_occurrences(**self._idle_exclusions(req))
        if not pending:
            return False
        loop = asyncio.get_running_loop()
        deadline = loop.time() + IDLE_SETTLE_SECONDS
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            await asyncio.sleep(min(IDLE_SETTLE_POLL_SECONDS, remaining))
            require_execution_work(self.agent)
            if all(task.done() for task in pending):
                break
        return True

    def _resolve_cohosted_agents(self) -> Optional[List[Any]]:
        """Every agent sharing this host process, or None for a single-agent host.

        Primary source is ``_cohosted_agents_provider`` (installed by
        AgentManager at registration). As a backstop, resolve the agent's
        attached ``_agent_manager``/``agent_manager`` — an agent registered
        outside ``AgentManager._load_one`` (e.g. the SpawnFeature
        lightweight-manager path) may lack the provider but still carry a
        manager backref, and its spawned children must still gate a whole-host
        restart (#F235).
        """
        provider = getattr(self.agent, "_cohosted_agents_provider", None)
        if provider is not None:
            try:
                return list(provider() or [self.agent])
            except Exception as e:  # pragma: no cover - defensive
                logger.warning("restart_coordinator: fleet provider failed: %s", e)
        for attr in ("_agent_manager", "agent_manager"):
            mgr = getattr(self.agent, attr, None)
            if mgr is not None and hasattr(mgr, "list_agents"):
                try:
                    return list(mgr.list_agents().values()) or [self.agent]
                except Exception:  # pragma: no cover - defensive
                    continue
        return None

    @staticmethod
    def _fleet_agent_label(agent: Any) -> str:
        """Name a fleet member in a deferral reason: display name AND DID.

        ``KestrelAgent`` has no ``name`` attribute — its display name lives in
        ``agent_name`` / ``_agent_name`` — so reading ``name`` alone rendered
        every real co-hosted blocker as a bare DID that had to be decoded by
        hand (#3347). The DID stays: it is the unambiguous identity.
        """
        did = str(getattr(agent, "did", "") or "")
        for attr in ("name", "agent_name", "_agent_name"):
            name = str(getattr(agent, attr, "") or "")
            if name and name != did:
                return f"{name} ({did})" if did else name
        return did or "?"

    def _fleet_agent_states(
        self, ignore_request_id: str = "", *, ignore_scheduled_task=None,
        ignore_scheduled_request_id: Optional[str] = None,
    ):
        """Each agent a whole-host restart stops, with its idle state (#F235).

        Yields ``(agent, state, cohosted)``, lazily, so a caller that stops
        at the first busy agent inspects no further. ``cohosted`` is False
        only for a genuine single-agent host, whose one state is the
        requester-only check. Only the REQUESTING agent excludes its own
        requester marker, its own scheduler occurrence and that occurrence's
        active request; a sibling defers the restart on ANY of them.
        """
        agents = self._resolve_cohosted_agents()
        if agents is None:
            # No fleet view — genuine single-agent host. Requester-only check
            # (behaviour-preserving).
            yield self.agent, self._agent_appears_idle(
                ignore_request_id=ignore_request_id, ignore_scheduled_task=ignore_scheduled_task,
                ignore_scheduled_request_id=ignore_scheduled_request_id,
            ), False
            return
        for other in agents:
            excl = ignore_request_id if other is self.agent else ""
            # Name individual tasks only for OUR agent. This reason is
            # persisted to the coordinator agent's event store and pushed on
            # its SSE stream, so a sibling's full task names would publish
            # its topology — peer counterparties, signal ids, DIDs live in
            # the per-instance tail — to a different tenant. A sibling's
            # background tasks are still described by KIND and age (#3347):
            # "busy" alone left a permanent task on one agent holding every
            # host restart off with nobody able to see what it was. A
            # sibling's request ids and dispatcher load stay hidden.
            yield other, self._agent_appears_idle(
                ignore_request_id=excl,
                agent=other,
                name_tasks=(other is self.agent),
                ignore_scheduled_task=ignore_scheduled_task if other is self.agent else None,
                ignore_scheduled_request_id=(
                    ignore_scheduled_request_id if other is self.agent else None
                ),
            ), True

    def _fleet_idle(
        self, ignore_request_id: str = "", *, ignore_scheduled_task=None,
        ignore_scheduled_request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Idleness across all agents before a whole-host restart (#F235).

        The multi-agent host installs ``agent._cohosted_agents_provider`` (a
        callable returning every co-hosted agent) at load time. When absent
        (single-agent host, or unwired), this degrades to the requester-only
        check — behaviour-preserving for the single-agent case. Only the
        REQUESTING agent excludes its own requester marker; a sibling defers
        the restart on ANY active request.
        """
        for other, state, cohosted in self._fleet_agent_states(
            ignore_request_id, ignore_scheduled_task=ignore_scheduled_task,
            ignore_scheduled_request_id=ignore_scheduled_request_id,
        ):
            if not state["idle"]:
                if not cohosted:
                    return state
                name = self._fleet_agent_label(other)
                blocker = dict(state.get("blocker") or {})
                blocker["scope"] = (
                    "requesting_agent" if other is self.agent
                    else "cohosted_agent"
                )
                return {
                    "idle": False,
                    "reason": f"co-hosted agent {name} busy ({state['reason']})",
                    "blocker": blocker,
                }
        return {"idle": True, "reason": "", "blocker": None}

    def _agent_appears_idle(
        self, ignore_request_id: str = "", agent: Any = None,
        name_tasks: bool = True,
        *, ignore_scheduled_task=None,
        ignore_scheduled_request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Idle check against an agent's in-flight surface.

        ``agent`` defaults to ``self.agent`` (the requesting agent). Passing a
        co-hosted sibling agent lets the fleet-idleness gate (#F235) evaluate
        every agent sharing this host process, not just the requester.

        The default ``KestrelAgent`` exposes ``_active_request_ids``
        (set of in-flight cognition request IDs) and
        ``_background_tasks`` (asyncio tasks the dispatcher started).
        Either non-empty → not idle.

        ``ignore_request_id`` is the chat/agent turn that filed the
        restart being evaluated. That turn's own active-request marker
        must not block the very restart it requested, so it is excluded
        from the active-request count for that specific row (#1561). All
        other active requests still count as busy.

        ``ignore_scheduled_request_id`` is the active request the coordinator
        tick running this check registered: a scheduled tool runs inside its
        own request lifecycle, so without it every tick found its own marker,
        milliseconds old, and deferred (#4598). ``ignore_scheduled_task`` is
        that tick's scheduler occurrence task.

        ``name_tasks`` is False for a co-hosted sibling: its request ids and
        dispatcher load are withheld, and its background tasks are described
        by kind and age rather than by full name (#3347).

        Optional dispatcher hooks ``in_flight_signals`` /
        ``active_count`` are consulted first if present (gives feature
        tests + extracted-feature deployments a cheap override).

        If NONE of these surfaces are available the agent's idleness
        is genuinely unknown — conservatively report busy so
        ``idle_agents_only`` policy does not silently lose its safety
        gate (codex P1 on PR #1512 round 1). Hosts that want eager
        restarts can use ``allow_busy_after_timeout``.
        """
        if agent is None:
            agent = self.agent
        any_surface_seen = False
        dispatcher = getattr(agent, "dispatcher", None)
        if dispatcher is not None:
            for attr in ("in_flight_signals", "active_count"):
                if hasattr(dispatcher, attr):
                    any_surface_seen = True
                    try:
                        val = getattr(dispatcher, attr)
                        if callable(val):
                            val = val()
                        if val:
                            return {
                                "idle": False,
                                "reason": (
                                    f"dispatcher reports {attr}={val}"
                                    if name_tasks
                                    else "dispatcher reports work in flight"
                                ),
                                "blocker": {
                                    "scope": "requesting_agent",
                                    "kind": "dispatcher",
                                    "surface": attr if name_tasks else None,
                                    "count": (
                                        int(val)
                                        if name_tasks and isinstance(val, int)
                                        else None
                                    ),
                                    "oldest_age_seconds": None,
                                },
                            }
                    except Exception:
                        # Treat introspection failure as "unknown" —
                        # the catch-all conservative fallback below
                        # handles it.
                        continue

        active_ids = getattr(agent, "_active_request_ids", None)
        if active_ids is not None:
            any_surface_seen = True
            # A finished/abandoned stream should have been cleared by the
            # endpoint's `finally` (`_cleanup_cancelled_request`). A client
            # disconnect or crashed generator can leave a request id
            # registered forever, permanently blocking `idle_agents_only`
            # restarts (#1558). Sweep ids older than the staleness window
            # before counting so a stale marker can never deadlock us.
            pruner = getattr(agent, "prune_stale_active_requests", None)
            if callable(pruner):
                try:
                    pruned = pruner(STALE_ACTIVE_REQUEST_SECONDS)
                    if pruned:
                        logger.info(
                            "restart_coordinator: swept %d stale active "
                            "request id(s) (older than %ds): %s",
                            len(pruned), STALE_ACTIVE_REQUEST_SECONDS,
                            pruned,
                        )
                except Exception as e:  # pragma: no cover - defensive
                    logger.debug(
                        "restart_coordinator: stale-request sweep "
                        "failed: %s", e,
                    )
            # Count blockers EXCLUDING the requester's own turn — that
            # marker should not defer the restart it filed (#1561) — and the
            # tick's own scheduled operation (#4598). The stale-request sweep
            # above is the backstop for abandoned markers; this is the normal
            # path for requester-self restarts.
            ignored = {ignore_request_id}
            if ignore_scheduled_request_id is not None:
                ignored.add(ignore_scheduled_request_id)
            try:
                blockers = [rid for rid in active_ids if rid not in ignored]
                n = len(blockers)
            except TypeError:
                n = 0
            if n:
                ages_fn = getattr(agent, "active_request_ages", None)
                blocker_ages: Dict[str, float] = {}
                if name_tasks and callable(ages_fn):
                    try:
                        blocker_ages = {
                            str(rid): float(age)
                            for rid, age in ages_fn().items()
                            if rid not in ignored
                        }
                    except (AttributeError, TypeError, ValueError):
                        blocker_ages = {}
                return {
                    "idle": False,
                    "reason": (
                        (
                            f"{n} active request id(s)"
                            f"{self._active_request_age_suffix(ignored, agent=agent)}"
                        )
                        if name_tasks
                        else "active request(s) in flight"
                    ),
                    "blocker": {
                        "scope": "requesting_agent",
                        "kind": "active_requests",
                        "count": n if name_tasks else None,
                        "oldest_age_seconds": (
                            max(blocker_ages.values()) if blocker_ages else None
                        ),
                    },
                }

        bg_tasks = getattr(agent, "_background_tasks", None)
        if bg_tasks is not None:
            any_surface_seen = True
            try:
                # Exclude fire-and-forget infrastructure bookkeeping
                # (signal_log: writes). It churns continuously under
                # heartbeat/scheduler load and would otherwise keep the
                # agent "busy" forever, never letting an idle restart
                # through (#1626). Real agent work (e.g. signal_dispatch:)
                # still counts.
                alive = [
                    t for t in bg_tasks
                    if t is not ignore_scheduled_task
                    and not t.done() and not _is_infra_background_task(t)
                ]
            except (TypeError, AttributeError):
                alive = []
            if alive:
                ages = [
                    age for age in (
                        _task_age_seconds(task, time.monotonic()) for task in alive
                    )
                    if age is not None
                ]
                # A co-hosted agent's tasks are described by KIND only; the
                # requester's own keep their full names (#3347, see
                # ``_describe_background_tasks``).
                summary = _describe_background_tasks(
                    alive, kinds_only=not name_tasks,
                )
                return {
                    "idle": False,
                    "reason": (
                        f"{len(alive)} background task(s) in flight: {summary}"
                    ),
                    "blocker": {
                        "scope": "requesting_agent",
                        "kind": "background_tasks",
                        "count": len(alive),
                        "oldest_age_seconds": max(ages) if ages else None,
                        "summary": summary,
                    },
                    # In memory only, for the settle wait (#3928); the
                    # blocker above is what a deferral records.
                    "blocking_tasks": tuple(alive),
                }

        if not any_surface_seen:
            # No introspection available — conservatively defer. The
            # operator can still force progress with the timeout
            # policy.
            return {
                "idle": False,
                "reason": "no idleness introspection on agent",
                "blocker": {
                    "scope": "requesting_agent",
                    "kind": "unknown",
                    "count": None,
                    "oldest_age_seconds": None,
                },
            }
        return {"idle": True, "reason": "", "blocker": None}

    def _active_request_age_suffix(
        self, ignored: set, agent: Any = None,
    ) -> str:
        """Append the oldest active-request age to a busy deferral reason.

        Observability for #1558: when a restart defers on ``agent busy``,
        the operator can see how old the in-flight request markers are
        relative to the staleness sweep window, so a near-stale id is
        visible before it ages out. The ``ignored`` markers (the requester's
        own turn, #1561, and the tick's own operation, #4598) are excluded so
        the reported age reflects only the requests still blocking the
        restart.
        """
        if agent is None:
            agent = self.agent
        ages_fn = getattr(agent, "active_request_ages", None)
        if not callable(ages_fn):
            return ""
        try:
            ages = ages_fn()
        except Exception:
            return ""
        ages = {
            rid: age for rid, age in ages.items() if rid not in ignored
        }
        if not ages:
            return ""
        oldest = max(ages.values())
        return (
            f"; oldest {int(oldest)}s of "
            f"{STALE_ACTIVE_REQUEST_SECONDS}s stale window"
        )

    @classmethod
    def _request_aged_past_timeout(
        cls, req, database_now: datetime,
    ) -> bool:
        """Has the request sat in pending/approved longer than 5 min?"""

        age = cls._request_age_seconds(req, database_now)
        return age is not None and age > 300

    @staticmethod
    def _age_seconds(value: Any, database_now: datetime) -> Optional[float]:
        """Return a non-negative UTC age for one persisted ISO timestamp."""

        try:
            requested = datetime.fromisoformat(value)
        except (TypeError, ValueError):
            return None
        if requested.tzinfo is None:
            requested = requested.replace(tzinfo=timezone.utc)
        return max(0.0, (database_now - requested).total_seconds())

    @classmethod
    def _request_age_seconds(
        cls, req, database_now: datetime,
    ) -> Optional[float]:
        """Age since the restart request was filed."""

        return cls._age_seconds(getattr(req, "requested_at", ""), database_now)

    @classmethod
    def _deferral_age_seconds(
        cls, req, database_now: datetime,
    ) -> Optional[float]:
        """Age of the current uninterrupted busy interval, if one exists."""

        return cls._age_seconds(
            getattr(req, "first_blocked_at", ""), database_now
        )

    async def _handle_update_then_restart(
        self, req,
    ) -> Optional[Dict[str, Any]]:
        """Run the request's update profile before its restart.

        Called while the row is in ``updating`` (set by the caller before
        the slow update begins). Returns ``None`` when the update
        succeeded and the caller should proceed to spawn the restart.
        Returns a ``{request_id, reason}`` dict when the request was
        handled here — moved back to ``pending`` (retryable) or to
        ``rejected`` (terminal) — and the caller should NOT restart.
        """
        now = lambda: datetime.now(timezone.utc).isoformat()  # noqa: E731

        profile = get_update_profile(req.update_profile)
        # Defensive re-validation: a row could have been inserted
        # outside request_restart. Unknown profile / bad inputs are
        # unsafe and unfixable by retry → terminal reject.
        if profile is None:
            await update_status(
                self._db, req.id,
                status="rejected",
                status_reason=(
                    f"unknown update profile {req.update_profile!r}"
                ),
                completed_at=now(),
                expected_current_status="updating",
                expected_authority_signature=req.authority_signature,
            )
            return {
                "request_id": req.id,
                "reason": f"rejected: unknown update profile "
                          f"{req.update_profile!r}",
            }
        canonical_repo_path = _canonical_update_repo_path(req.update_repo_path)
        if (
            not is_valid_target_ref(req.update_target_ref)
            or canonical_repo_path != req.update_repo_path
            or not repo_is_git_checkout(canonical_repo_path or "")
        ):
            await update_status(
                self._db, req.id,
                status="rejected",
                status_reason=(
                    "invalid update target_ref/repo_path: "
                    f"ref={req.update_target_ref!r} "
                    f"repo={req.update_repo_path!r}"
                ),
                completed_at=now(),
                expected_current_status="updating",
                expected_authority_signature=req.authority_signature,
            )
            return {
                "request_id": req.id,
                "reason": "rejected: invalid update target_ref/repo_path",
            }

        if is_agent_request_seal(req):
            refused = await self._agent_update_boundary_refusal(req)
            if refused is not None:
                return refused

        update = await self._run_update(req, profile)
        try:
            await record_update_log(
                self._db, req.id, json.dumps(update),
            )
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(
                "restart_coordinator: failed to persist update log for "
                "%s: %s", req.id, e,
            )

        refusal = update.get("constitution_refusal") or update.get(
            "offline_migration_refusal"
        )
        if refusal:
            # Not retryable: the fetched revision, or the code the update
            # installed, governs by a constitution an agent is not anchored
            # to (only a Sovereign reanchor can change that, #3517), or
            # requires an offline migration an agent database has not had
            # (only an operator can run it, #3832). Polling again cannot.
            reason = refusal
            await update_status(
                self._db, req.id,
                status="refused",
                status_reason=reason,
                completed_at=now(),
                expected_current_status="updating",
                expected_authority_signature=req.authority_signature,
            )
            return {"request_id": req.id, "reason": f"refused: {reason}"}

        if not update["ok"]:
            # Fetch/checkout/install failed before any restart, or the
            # adoption checks could not be recorded (#3522). Leave the
            # request retryable — the next poll re-runs the idempotent
            # profile — unless sovereign rotation revoked its authority while
            # the update was in flight. That case becomes terminal instead of
            # remaining stranded in the unpolled ``updating`` state.
            unrecorded = update.get("constitution_checks_unrecorded")
            failure_reason = unrecorded or (
                f"update failed at step {update.get('failed_step')!r}; "
                "left retryable (see update_log)"
            )
            recovered_status = await self._recover_failed_restart_dispatch(
                req.id,
                reason=failure_reason,
                active_status="updating",
                authority_context="failed update",
                # The coordinator caller reloads the landed row and emits its
                # exact outcome. Emitting here as well duplicates the durable
                # audit row and live SSE transition.
                emit_status=False,
            )
            return {
                "request_id": req.id,
                "reason": (
                    (
                        "constitution adoption checks could not be recorded; "
                        if unrecorded
                        else f"update failed at step {update.get('failed_step')!r}; "
                    )
                    + (
                        "retryable"
                        if recovered_status == "pending"
                        else "terminal: authority revoked"
                        if recovered_status == "rejected"
                        else "state changed concurrently"
                    )
                ),
            }
        return None

    async def _agent_update_boundary_refusal(
        self, req,
    ) -> dict[str, Any] | None:
        """Last agent-bounds check before an agent's update profile runs.

        Per-tick verification may reuse a git answer for a few seconds; here,
        immediately before the profile's ``git fetch``, ``origin/HEAD`` and the
        local tag namespace are re-read uncached, and origin itself is asked
        whether a tag shadows the branch (a tag created there since the last
        fetch is not yet local, and ``fetch origin <name>`` would select it).
        An exceeded bound is terminal; an origin that cannot be asked leaves
        the row retryable, exactly like a failed fetch would.
        """

        def _reject_reason(bound: str, detail: str) -> str:
            return (
                "authority denied: agent-requested restart is outside the "
                f"agent-requestable bound on {bound}: {detail}"
            )

        exceeded = await asyncio.to_thread(agent_update_boundary_violation, req)
        if exceeded is None:
            remote_tag = await asyncio.to_thread(
                origin_has_tag, req.update_repo_path, req.update_target_ref,
            )
            if remote_tag is None:
                reason = (
                    "could not ask origin whether a tag shadows branch "
                    f"{req.update_target_ref!r}; left retryable"
                )
                await self._recover_failed_restart_dispatch(
                    req.id,
                    reason=reason,
                    active_status="updating",
                    authority_context="agent update boundary",
                    emit_status=False,
                )
                return {"request_id": req.id, "reason": reason}
            if remote_tag:
                exceeded = (
                    "target_ref",
                    (
                        f"origin has a tag named {req.update_target_ref!r} "
                        "beside the default branch; git fetch would land on "
                        "the tag, not the branch"
                    ),
                )
        if exceeded is None:
            return None
        reason = _reject_reason(*exceeded)
        await update_status(
            self._db, req.id,
            status="rejected",
            status_reason=reason,
            completed_at=datetime.now(timezone.utc).isoformat(),
            expected_current_status="updating",
            expected_authority_signature=req.authority_signature,
        )
        return {"request_id": req.id, "reason": f"rejected: {reason}"}

    async def _run_update(self, req, profile) -> Dict[str, Any]:
        """Execute a profile's update steps, capturing each outcome.

        Returns a JSON-serialisable audit dict: per-step results, the
        resolved commit, and the migration outcome. Stops at the first
        mutating step that fails.
        """
        steps = profile.build_steps(
            repo_path=req.update_repo_path,
            target_ref=req.update_target_ref,
            allow_migrations=bool(req.update_allow_migrations),
        )
        results: List[Dict[str, Any]] = []
        resolved_ref = ""
        ok = True
        failed_step: Optional[str] = None
        constitution_refusal: Optional[str] = None
        # Why this attempt's checks could not be recorded: the request is then
        # neither refused nor restarted, and the next tick tries again (#3522).
        checks_unrecorded: Optional[str] = None
        installed = False
        constitution_checks: List[Dict[str, Any]] = []
        # What the offline migration gate decided at each stage (#3832); its
        # refusal is terminal, like the adoption gate's.
        migration_checks: List[Dict[str, Any]] = []
        migration_refusal: Optional[str] = None
        # The one commit the fetch landed, pinned right after it: what the
        # checks judge and what every later step checks out (#3832).
        fetched_commit = ""
        try:
            # Clear the previous attempt's checks before this one runs, so the
            # row never presents them as this attempt's.
            await self._record_constitution_checks(req, constitution_checks)
            for step in steps:
                if step.names_fetched_commit:
                    if not fetched_commit:
                        # A profile step names the fetched commit, but no
                        # fetch pinned one: it would run against nothing.
                        results.append({
                            "step": step.name,
                            "argv": list(step.argv),
                            "returncode": None,
                            "ok": False,
                            "error": "no fetched commit was pinned before this step",
                            "stdout_tail": "",
                            "stderr_tail": "",
                        })
                        ok = False
                        failed_step = step.name
                        break
                    step = step.bound(fetched_commit)
                outcome = await self._run_update_step(step)
                results.append(outcome)
                if step.name == "resolve_ref" and outcome.get("ok"):
                    resolved_ref = (outcome.get("stdout_tail") or "").strip()
                if not outcome.get("ok") and not (
                    step.read_only or step.allow_failure
                ):
                    ok = False
                    failed_step = step.name
                    break
                if step.name == "fetch":
                    # FETCH_HEAD names whatever the last fetch in this checkout
                    # wrote, and another fetch can rewrite it. Resolve it to
                    # one commit now: the checks judge that commit and every
                    # later step lands it, so a revision nothing judged cannot
                    # be checked out (#3832).
                    pinned = await self._pin_fetched_commit(req.update_repo_path)
                    results.append(pinned)
                    if not pinned["ok"]:
                        ok = False
                        failed_step = _PIN_FETCHED_COMMIT_STEP
                        break
                    fetched_commit = pinned["stdout_tail"]
                    # The fetch only moved remote-tracking refs. Judge the
                    # revision it fetched before checkout lands it: an agent
                    # not anchored to that revision's constitution would boot
                    # into Safe Mode, and refusing now leaves the checkout as
                    # it was (#3517).
                    check, constitution_refusal = (
                        await self._check_constitution_adoption(
                            stage=_FETCHED_REVISION_CHECK,
                            repo_path=req.update_repo_path,
                            revision=fetched_commit,
                        )
                    )
                    constitution_checks.append(check)
                    await self._record_constitution_checks(
                        req, constitution_checks,
                    )
                    if constitution_refusal is not None:
                        ok = False
                        failed_step = "constitution_adoption"
                        break
                    # Nor may checkout land a revision that requires an offline
                    # migration an agent database has not had: that agent
                    # would refuse to start on it, and only an operator can
                    # migrate it (#3832). Its declarations are read from the
                    # fetched revision; the checkout is still as it was.
                    check, migration_refusal = await self._check_offline_migrations(
                        stage=_FETCHED_REVISION_CHECK,
                        repo_path=req.update_repo_path,
                        revision=fetched_commit,
                    )
                    migration_checks.append(check)
                    if migration_refusal is not None:
                        ok = False
                        failed_step = "offline_migration"
                        break

            if ok:
                installed = True
                # The check after the fetch ran this host's resolver over the
                # fetched bytes. A revision can also change how they are
                # rendered, which only the code just installed can say: judge
                # it in a fresh interpreter before anything restarts (#3517).
                check, installed_refusal = (
                    await self._check_constitution_adoption(
                        stage=_INSTALLED_CODE_CHECK,
                    )
                )
                constitution_checks.append(check)
                await self._record_constitution_checks(req, constitution_checks)
                if installed_refusal is not None:
                    ok = False
                    failed_step = "constitution_adoption"
                    constitution_refusal = (
                        f"{installed_refusal} The update itself is installed; "
                        "only the restart was refused."
                    )
                else:
                    # The fetched revision's declarations were judged by this
                    # host's probes; the installed code now judges its own,
                    # with its own probes, before anything restarts.
                    check, installed_migration_refusal = (
                        await self._check_offline_migrations(
                            stage=_INSTALLED_CODE_CHECK,
                        )
                    )
                    migration_checks.append(check)
                    if installed_migration_refusal is not None:
                        ok = False
                        failed_step = "offline_migration"
                        migration_refusal = (
                            f"{installed_migration_refusal} The update itself "
                            "is installed; only the restart was refused."
                        )
        except _ConstitutionChecksUnrecorded as exc:
            ok = False
            failed_step = "constitution_checks"
            constitution_refusal = None
            checks_unrecorded = f"{exc}; left retryable"
            if installed:
                checks_unrecorded += (
                    ". The update itself is installed; only the restart was "
                    "deferred."
                )

        if not profile.supports_migrations:
            migration = {
                "ran": False,
                "reason": (
                    f"profile {profile.name!r} defines no explicit "
                    "migration step; sovereign schema migrates additively "
                    "on the next boot"
                ),
            }
        elif not req.update_allow_migrations:
            migration = {
                "ran": False,
                "reason": "allow_migrations=false on the request",
            }
        else:
            migration = {"ran": True, "reason": "profile-defined migration"}

        return {
            "ok": ok,
            "profile": profile.name,
            "repo_path": req.update_repo_path,
            "target_ref": req.update_target_ref,
            "resolved_ref": resolved_ref,
            "allow_migrations": bool(req.update_allow_migrations),
            "steps": results,
            "migration": migration,
            "failed_step": failed_step,
            "constitution_refusal": constitution_refusal,
            "constitution_checks_unrecorded": checks_unrecorded,
            "offline_migration_checks": migration_checks,
            "offline_migration_refusal": migration_refusal,
        }

    async def _pin_fetched_commit(self, repo_path: str) -> Dict[str, Any]:
        """Resolve what the fetch landed to one commit, as an update-log outcome.

        ``stdout_tail`` is the commit id when ``ok``. Anything git prints that
        is not a commit id fails the outcome: nothing could then be judged
        (#3832).
        """
        outcome = await self._exec_update_step(
            UpdateStep(
                _PIN_FETCHED_COMMIT_STEP,
                [
                    "git", "-C", repo_path,
                    "rev-parse", "--verify", "FETCH_HEAD^{commit}",
                ],
            )
        )
        commit = (outcome.get("stdout_tail") or "").strip()
        if outcome.get("ok") and not _COMMIT_ID.fullmatch(commit):
            return {
                **outcome,
                "ok": False,
                "error": f"FETCH_HEAD resolved to {commit!r}, not a commit id",
            }
        return {**outcome, "stdout_tail": commit}

    async def _run_update_step(self, step) -> Dict[str, Any]:
        """Run one allowlisted argv step; capture rc + truncated output.

        Uses ``create_subprocess_exec`` (argv list, never a shell) so a
        crafted ref/path can never inject a command.

        A step that ``reports_lock_findings`` is given a private file to write
        its lock findings to (:data:`SYNC_LOCK_REPORT_ENV`), and its outcome
        carries them whole (:func:`_lock_findings_fields`): its output is cut to
        a tail, and every finding must reach ``update_log`` (#3324).
        """
        if getattr(step, "native", None) == "reattach_branch":
            return await self._reattach_branch_step(step)
        if not getattr(step, "reports_lock_findings", False):
            return await self._exec_update_step(step)
        with tempfile.TemporaryDirectory(prefix="kestrel-lock-report-") as private:
            report = Path(private) / "lock-findings.json"
            outcome = await self._exec_update_step(
                step, env={**os.environ, SYNC_LOCK_REPORT_ENV: str(report)},
            )
            outcome.update(_lock_findings_fields(report))
        return outcome

    async def _exec_update_step(
        self, step, env: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Run *step*'s argv in *env* (None: this process's) and capture it."""
        try:
            proc = await asyncio.create_subprocess_exec(
                *step.argv,
                cwd=step.cwd,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()
            rc = proc.returncode
        except Exception as e:
            return {
                "step": step.name,
                "argv": list(step.argv),
                "returncode": None,
                "ok": False,
                "error": str(e),
                "stdout_tail": "",
                "stderr_tail": "",
            }
        return {
            "step": step.name,
            "argv": list(step.argv),
            "returncode": rc,
            "ok": rc == 0,
            "stdout_tail": _tail(stdout),
            "stderr_tail": _tail(stderr),
        }

    async def _reattach_branch_step(self, step) -> Dict[str, Any]:
        """Native reattach: land the local branch on the fetched commit.

        Runs after the profile's ``checkout --detach`` of the commit the
        coordinator pinned after the fetch, which arrives as the step's third
        native argument (#3832). A single
        argv command cannot express the required guard — a name can exist
        as BOTH a tag and a branch, and ``git fetch <name>`` lands on the
        TAG commit, so attaching to ``origin/<name>`` could install a
        different commit than the one fetched (codex P2 on the reattach
        change). Intent is decided from what the fetch actually selected —
        the ``FETCH_HEAD`` file records ``tag '<ref>'`` / ``branch
        '<ref>'`` per fetched ref — never from local tag state (a stale
        local tag shadowing a branch must not force tag intent, codex
        round-2). Plain plumbing throughout (each call
        ``create_subprocess_exec``, never a shell):

        1. fetch selected ``tag '<ref>'``    → skip, stay detached.
        2. fetch selected no ``branch '<ref>'`` (sha target) → skip.
        3. ``origin/<ref>`` != the pinned commit → skip (defensive).
        4. otherwise ``checkout -B <ref> <pinned commit>`` and set the branch
           upstream to ``origin/<ref>`` — a NEW local branch without
           ``@{u}`` would fail the next ``kestrel update``'s pull, which
           merges ``@{u}`` (codex round-2).

        Never ``FETCH_HEAD^{commit}``: another fetch may have rewritten it
        since the commit was judged and checked out.

        Skips report ``ok=True`` with the reason in ``stdout_tail``; the
        step is additionally ``allow_failure`` so even unexpected git
        errors never abort the update.
        """
        repo, ref, fetched = step.native_args
        # A caller may pass the fully-qualified form (refs/heads/main —
        # accepted by is_valid_target_ref); FETCH_HEAD records the SHORT
        # name ("branch 'main'"), and checkout/upstream want it too
        # (codex round-3).
        if ref.startswith("refs/heads/"):
            ref = ref[len("refs/heads/"):]

        async def _git(*args: str):
            proc = await asyncio.create_subprocess_exec(
                "git", "-C", repo, *args,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()
            return proc.returncode, _tail(stdout), _tail(stderr)

        def _outcome(ok: bool, rc, out: str, err: str = "") -> Dict[str, Any]:
            return {
                "step": step.name,
                "argv": list(step.argv),
                "returncode": rc,
                "ok": ok,
                "stdout_tail": out,
                "stderr_tail": err,
            }

        try:
            # What did the fetch select for <ref>? FETCH_HEAD lines look
            # like: "<sha>\t(not-for-merge)?\tbranch 'x' of <url>".
            rc, fetch_head_rel, _err = await _git(
                "rev-parse", "--git-path", "FETCH_HEAD"
            )
            if rc != 0:
                return _outcome(
                    True, 0, "skip: no FETCH_HEAD; staying detached"
                )
            fh = Path(fetch_head_rel.strip())
            if not fh.is_absolute():
                fh = Path(repo) / fh
            try:
                fetch_lines = fh.read_text().splitlines()
            except OSError:
                return _outcome(
                    True, 0, "skip: unreadable FETCH_HEAD; staying detached"
                )
            # Only the FOR-MERGE line(s) (empty second tab-field) name the
            # ref the fetch selected for the requested refspec; ``--tags``
            # also writes incidental ``not-for-merge`` tag lines which
            # must not decide intent (codex round-4: an origin tag merely
            # sharing the branch's short name would otherwise force a
            # skip even though the branch was selected).
            selected = []
            for line in fetch_lines:
                parts = line.split("\t")
                if len(parts) >= 3 and not parts[1].strip():
                    selected.append(parts[2])
            if any(f"tag '{ref}'" in desc for desc in selected):
                return _outcome(
                    True, 0,
                    f"skip: fetch selected tag {ref!r}; staying detached",
                )
            if not any(f"branch '{ref}'" in desc for desc in selected):
                return _outcome(
                    True, 0,
                    f"skip: fetch selected no branch {ref!r}; "
                    "staying detached",
                )
            rc, branch_sha, _err = await _git(
                "rev-parse", "--verify", "--quiet",
                f"refs/remotes/origin/{ref}^{{commit}}",
            )
            if rc != 0:
                return _outcome(
                    True, 0,
                    f"skip: no origin branch {ref!r}; staying detached",
                )
            if branch_sha.strip() != fetched:
                return _outcome(
                    True, 0,
                    f"skip: origin/{ref} != the fetched commit; staying detached",
                )
            rc, out, err = await _git("checkout", "-B", ref, fetched)
            if rc != 0:
                return _outcome(False, rc, out, err)
            rc, up_out, up_err = await _git(
                "branch", f"--set-upstream-to=refs/remotes/origin/{ref}", ref
            )
            return _outcome(rc == 0, rc, out + "\n" + up_out, err + up_err)
        except Exception as e:
            return {
                "step": step.name,
                "argv": list(step.argv),
                "returncode": None,
                "ok": False,
                "error": str(e),
                "stdout_tail": "",
                "stderr_tail": "",
            }

    def _spawn_restart_subprocess(self) -> subprocess.Popen:
        """Spawn a detached ``kestrel restart`` subprocess.

        ``start_new_session=True`` dissociates the child from the
        Kestrel host's process group so the restart survives our
        impending shutdown. ``close_fds=True`` ensures we leak no
        file descriptors into the new session.

        Returns the handle so the caller can verify the child actually stayed
        up. ``Popen`` only raises when the binary cannot be exec'd at all — a
        child that starts and immediately dies raises nothing, and discarding
        the handle made that outcome indistinguishable from success (#2667).

        ``stderr`` goes to a FILE, not ``DEVNULL`` and deliberately not a pipe.
        DEVNULL threw away the only evidence of why a dispatch failed. A pipe
        would be worse than either: this child must OUTLIVE us, and a pipe's
        read end dies with us, so a successful restart would leave the child
        taking EPIPE on its next stderr write — we would be breaking the very
        restart we are trying to perform. A chatty child would also block on a
        full pipe buffer that nobody is reading. A file has neither problem
        and still survives for us to read.
        """
        cmd: List[str]
        kestrel_bin = shutil.which("kestrel")
        if kestrel_bin:
            cmd = [kestrel_bin, "restart"]
        else:
            cmd = [sys.executable, "-m", "kestrel_sovereign.cli", "restart"]
        logger.info(
            "restart_coordinator: spawning detached restart %s", cmd,
        )
        stderr_file = tempfile.NamedTemporaryFile(
            prefix="kestrel-restart-", suffix=".err", delete=False,
        )
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            # Our copy of the descriptor is not needed once the child holds
            # one; the path is what we read back.
            stderr_file.close()
        # Carried on the handle so the watchdog can find it without threading
        # a second value through every call site.
        proc._kestrel_stderr_path = stderr_file.name  # type: ignore[attr-defined]
        logger.info(
            "restart_coordinator: restart subprocess pid=%s (stderr: %s)",
            proc.pid, stderr_file.name,
        )
        return proc

    def _restart_dispatch_failure(
        self, proc: subprocess.Popen,
    ) -> Optional[str]:
        """Why the restart dispatch failed, or ``None`` if it looks healthy.

        A successful restart kills THIS process, so still being alive while
        the child has already exited means the restart did not happen.

        Only an integer exit status counts as evidence. Anything else —
        a still-running child, or a handle that cannot report a status —
        returns ``None``: claiming a failure we cannot demonstrate would
        bounce a restart that is actually in flight.
        """
        try:
            returncode = proc.poll()
        except Exception:  # pragma: no cover - defensive
            return None
        if not isinstance(returncode, int):
            return None
        # The child is gone and we are not. Read what it said on the way out.
        detail = self._read_restart_stderr_tail(proc)
        reason = (
            f"restart subprocess (pid {proc.pid}) exited {returncode} "
            "without restarting the host"
        )
        return f"{reason}: {detail}" if detail else reason

    @staticmethod
    def _sweep_orphaned_restart_stderr(max_age_seconds: int = 86400) -> int:
        """Delete restart stderr files left behind by SUCCESSFUL restarts.

        The failure path cleans up its own file when it reads the tail. The
        success path cannot: the restart kills this process mid-flight, so the
        file is orphaned by definition. Without a sweep that is one small file
        per restart, forever. Best-effort — a restart must never fail because
        housekeeping did.
        """
        removed = 0
        cutoff = time.time() - max_age_seconds
        try:
            candidates = glob.glob(
                os.path.join(tempfile.gettempdir(), "kestrel-restart-*.err")
            )
        except OSError:  # pragma: no cover - defensive
            return 0
        for path in candidates:
            try:
                if os.path.getmtime(path) < cutoff:
                    os.unlink(path)
                    removed += 1
            except OSError:
                continue
        if removed:
            logger.info(
                "restart_coordinator: swept %d orphaned restart stderr "
                "file(s)", removed,
            )
        return removed

    @staticmethod
    def _read_restart_stderr_tail(proc) -> str:
        """Last stderr line of a dead restart child, and clean up its file."""
        path = getattr(proc, "_kestrel_stderr_path", None)
        if not path:
            return ""
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                # Bounded: a failing child can be arbitrarily chatty and this
                # string ends up in a status reason and a log line.
                lines = fh.read(_OUTPUT_TAIL_CHARS).strip().splitlines()
            return lines[-1] if lines else ""
        except OSError:
            return ""
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _arm_restart_dispatch_watch(self, proc, request_id: str) -> bool:
        """Start the dispatch watchdog, if this host can carry one.

        A host with no background-task machinery (embedded runtime, test
        double) cannot supervise the child. That must not fail the restart
        itself — it only means this row's recovery falls to
        ``_reconcile_stranded_executing_rows``, which needs no task at all.
        Returns whether the watch was armed.
        """
        if not callable(getattr(self.agent, "_track_background_task", None)):
            logger.debug(
                "restart_coordinator: no background-task support; restart "
                "dispatch for %s falls back to the stranded-row sweep",
                request_id,
            )
            return False
        self._track_owned_background_task(
            self._watch_restart_dispatch(proc, request_id),
            name=f"restart_dispatch_watch:{request_id}",
        )
        return True

    async def _watch_restart_dispatch(self, proc, request_id: str) -> None:
        """Recover the row if the detached restart dies instead of restarting.

        Runs as a background task rather than inline: the coordinator tick
        must not block for the grace window, and on the happy path this
        process stops mid-wait: its shutdown cancels the task, or the restart's
        SIGKILL ends it, and either way it never finishes.

        Without this the failure had no record at all — ``Popen`` returning is
        not evidence the restart happened, so the row sat ``executing``
        forever with ``completed_at`` null and no error event, while the host
        kept running old code with the update's new dependencies already
        installed underneath it (#2667).
        """
        # POLL until the child exits rather than checking once at a deadline.
        # A child that fails can exit at any point in the window: at once (no
        # ``kestrel`` binary, a refused constitution check) or only after
        # ``cmd_terminate`` has given a host it signalled the whole stop
        # deadline and a SIGKILL that did not take. A single late check would
        # report the early failure late, and a single early one would miss
        # the late failure and leave recovery to the 600s reconciler. We are
        # alive for the whole window by definition, so polling is free.
        grace = getattr(
            self, "_restart_dispatch_grace", RESTART_DISPATCH_GRACE_SECONDS,
        )
        deadline = time.monotonic() + grace
        reason = None
        while True:
            reason = self._restart_dispatch_failure(proc)
            if reason is not None:
                break
            if time.monotonic() >= deadline:
                break
            await asyncio.sleep(min(_DISPATCH_POLL_SECONDS, grace))
        if reason is None:
            return
        logger.error("restart_coordinator: %s", reason)
        row = await get_request(self._db, request_id)
        if row is None or row.status != "executing":
            return

        # Returning the row to ``pending`` means the next tick re-dispatches.
        # For a permanently broken restart (missing binary, a uid that cannot
        # signal the host) that turns "stuck forever" into "flaps forever":
        # a doomed subprocess every minute, each with its own status event and
        # error log. After a few identical failures in this boot, stop and say
        # so terminally instead of retrying into the same wall.
        attempts = self._dispatch_failures.get(request_id, 0) + 1
        self._dispatch_failures[request_id] = attempts
        give_up = attempts >= MAX_RESTART_DISPATCH_ATTEMPTS
        next_status = "rejected" if give_up else "pending"
        next_reason = (
            f"{reason}; giving up after {attempts} dispatch attempts this boot"
            if give_up else reason
        )

        if give_up:
            moved = await update_status(
                self._db, request_id,
                status=next_status,
                status_reason=next_reason,
                completed_at=datetime.now(timezone.utc).isoformat(),
                expected_current_status="executing",
            )
        else:
            recovered_status = await self._recover_failed_restart_dispatch(
                request_id,
                reason=next_reason,
            )
            moved = recovered_status is not None
        if not moved:
            return
        if not give_up:
            if recovered_status == "rejected":
                self._dispatch_failures.pop(request_id, None)
            return
        self._executing_since.pop(request_id, None)
        if give_up:
            self._dispatch_failures.pop(request_id, None)
            logger.error(
                "restart_coordinator: rejecting restart %s after %d failed "
                "dispatch attempts", request_id, attempts,
            )
        await self._emit_status_event(
            row, state=next_status,
            **(
                {"status_reason": next_reason} if give_up
                else {"deferral_reason": next_reason}
            ),
        )

    async def _reconcile_stranded_executing_rows(self) -> List[str]:
        """Return rows this boot stranded in ``executing`` to ``pending``.

        A row stamped with THIS process's boot id is a restart that was
        dispatched but never happened — a restart that HAD happened would be
        running a different process with a different id. Past
        ``STALE_EXECUTING_SECONDS`` it is not "still in flight", it is stuck.

        Before this, nothing could move such a row: the coordinator scans only
        pending/approved, and ``cancel_restart_request`` refuses executing
        rows. It sat there permanently, and worse, the NEXT unrelated restart
        would see a row whose ``executing_boot_id`` no longer matches the new
        process and terminalize it as "completed — post-restart sweep observed
        agent re-init", reporting success for a restart that never ran (#2667).

        Returns the ids reset, for the caller's audit trail.
        """
        if self._db is None:
            return []
        reset: List[str] = []
        now = time.monotonic()
        for row in await list_requests(self._db, status="executing"):
            if row.executing_boot_id != _PROCESS_BOOT_ID:
                # A prior boot's row: the restart provably happened, so this
                # belongs to the post-restart wake sweep, not here.
                continue
            # Age is measured from when THIS process crossed the row into
            # ``executing``, not from ``requested_at`` — a row that queued for
            # hours before dispatch would otherwise look instantly stale.
            started = self._executing_since.get(row.id)
            if started is not None and (now - started) < STALE_EXECUTING_SECONDS:
                continue
            if started is None:
                # Stamped by this process but absent from the in-flight map:
                # the dispatch that owned it is gone (feature reload, cancelled
                # task) and nothing is waiting on it.
                #
                # This branch must still wait. ``_PROCESS_BOOT_ID`` is
                # module-scoped but the map is per-INSTANCE, so a feature
                # reload inside the same process starts with an empty map and
                # would otherwise take this branch — with no age check at all —
                # and reset a dispatch the previous instance started moments
                # ago. Requiring this instance to have been up for the same
                # window closes that, since a genuinely stranded row is going
                # nowhere and can wait.
                if (now - self._instance_started_at) < STALE_EXECUTING_SECONDS:
                    continue
                reason = (
                    "restart row is executing under this process with no "
                    "dispatch in flight; the restart did not happen"
                )
            else:
                reason = (
                    "restart dispatched but this process is still running "
                    f"after {STALE_EXECUTING_SECONDS}s; the restart did not "
                    "happen"
                )
            recovered_status = await self._recover_failed_restart_dispatch(
                row.id,
                reason=reason,
            )
            if recovered_status is None:
                continue
            if recovered_status == "rejected":
                continue
            logger.error(
                "restart_coordinator: recovered stranded executing row %s "
                "(%s)", row.id, reason,
            )
            reset.append(row.id)
        return reset

    async def _reset_interrupted_updates(self) -> None:
        """Reset rows stuck in ``updating`` back to ``pending`` for retry.

        A row reaches ``updating`` only while an ``update_then_restart``
        profile runs (git fetch/checkout + ``uv sync``). At boot, any
        such row is necessarily a leftover from a previous process whose
        host went down mid-update — the update never finished and we
        never restarted into the new code. Unlike an ``executing`` row,
        this must NOT be reported as a completed restart (its
        ``resolved_ref`` would be empty/stale and the checkout may be
        half-applied). The profile steps are idempotent, so the safe
        recovery is to make the request retryable; the next coordinator
        poll re-runs the update cleanly.
        """
        if self._db is None:
            return
        try:
            agent_id = self._scoped_agent_did()
        except AgentIdentityUnavailable:
            return
        stuck = await list_requests(
            self._db, status="updating", agent_id=str(agent_id),
        )
        for row in stuck:
            moved = await update_status(
                self._db, row.id,
                status="pending",
                status_reason=(
                    "host restarted mid-update before the restart could "
                    "run; update incomplete — reset to pending for retry"
                ),
                expected_current_status="updating",
            )
            if moved:
                continue
            # The request row is not its own authority. A valid execution
            # claim grants a separate, one-shot retry permission; terminal
            # transitions revoke it. If only the caller-editable row says an
            # update is in flight, reject that forged/replayed state rather
            # than minting a fresh lifecycle generation from it.
            fresh = await get_request(self._db, row.id)
            if fresh is None or fresh.status != "updating":
                continue
            reason = (
                "interrupted update has no durable retry authority; refusing "
                "to revive a consumed host mutation"
            )
            rejected = await update_status(
                self._db,
                fresh.id,
                status="rejected",
                status_reason=reason,
                completed_at=datetime.now(timezone.utc).isoformat(),
                expected_current_status="updating",
                expected_authority_signature=fresh.authority_signature,
            )
            if rejected:
                logger.error(
                    "restart_coordinator: rejected unauthorized interrupted "
                    "update row %s",
                    fresh.id,
                )
                await self._emit_status_event(
                    fresh,
                    state="rejected",
                    status_reason=reason,
                )

    async def _reap_post_restart_rows(self) -> List[asyncio.Task[Any]]:
        """Sweep ``executing`` rows this agent filed and wake the
        requesting agent with one ``restart.completed`` COGNITION signal
        per row.

        A prior-boot ``executing`` row is terminalized to ``completed`` (with
        ``completed_at``) IMMEDIATELY — the restart provably happened, since a
        different process is running this sweep — and only THEN is the wake
        dispatched (#1819). This is the fix for the inconsistency where the wake
        turn observed the row still ``executing`` with no ``completed_at`` while
        the wake payload claimed completion, and the ``completed`` status bubble
        appeared AFTER the wake message.

        Wake delivery is tracked separately via the durable ``wake_delivered``
        flag, preserving the #1796 retry guarantee without overloading the row's
        status: the wake is (re)dispatched while ``wake_delivered`` is 0, and the
        flag is set only once the COGNITION dispatch returns ``Status.OK`` (NOT on
        mere enqueue, NOT on ``COALESCED``). An undelivered wake leaves the row
        ``completed`` with ``wake_delivered=0`` so the next sweep (the
        ``restart_coordinator`` cron tick, or the next boot) retries it.

        This sweep runs both at ``initialize`` (post-reboot) AND on every
        live ``restart_coordinator`` cron tick (the retry backstop). To
        keep the cron tick from falsely completing a restart that has NOT
        happened — a row this same process just crossed to ``executing``
        whose detached ``kestrel restart`` is still in flight or failed to
        kill the parent — only rows stamped by a DIFFERENT process are
        woken. A row stamped with the current ``_PROCESS_BOOT_ID`` stays
        visibly ``executing`` (a real restart would have replaced this
        process and given it a fresh id).
        """
        if self._db is None:
            return []
        try:
            agent_id = self._scoped_agent_did()
        except AgentIdentityUnavailable:
            return []
        needing_wake = await list_requests_needing_wake(
            self._db, agent_id=str(agent_id),
        )
        if not needing_wake:
            return []

        dispatcher = getattr(self.agent, "dispatcher", None)
        dispatcher_usable = (
            dispatcher is not None
            and hasattr(dispatcher, "enqueue_signal")
        )
        wake_tasks: List[asyncio.Task[Any]] = []
        for row in needing_wake:
            # A row stamped by THIS process is a restart still in flight
            # (or a detached restart that failed to kill the parent), not
            # one that already completed — skip it so a failed restart is
            # not silently masked as success (#1796).
            if row.executing_boot_id == _PROCESS_BOOT_ID:
                continue
            # Terminalize FIRST (the restart is provably done), so the wake
            # turn and the completed bubble both see a consistent completed
            # row (#1819). Already-completed rows here are wake retries — skip
            # re-terminalizing (and re-emitting the bubble).
            if row.status == "executing":
                terminalized = await self._terminalize_completed(
                    row, datetime.now(timezone.utc).isoformat(),
                )
                if not terminalized:
                    # The durable ``executing`` → ``completed`` write did not
                    # land (a concurrent sweep beat us to it). Re-read the
                    # authoritative row and only deliver the wake once it is
                    # genuinely ``completed`` — never fire a completion wake
                    # against a row still ``executing`` in the DB (#1801).
                    fresh = await get_request(self._db, row.id)
                    if fresh is None or fresh.status != "completed":
                        continue
                    row = fresh
            wake_task = await self._deliver_restart_completed(
                row, str(agent_id), dispatcher, dispatcher_usable,
            )
            if wake_task is not None:
                wake_tasks.append(wake_task)
        return wake_tasks

    async def _deliver_restart_completed(
        self, row, agent_id: str, dispatcher, dispatcher_usable: bool,
    ) -> Optional[asyncio.Task[Any]]:
        """Dispatch one ``restart.completed`` wake for an already-terminalized
        row and gate ``wake_delivered`` on the wake actually landing (#1819).

        The row is ``completed`` before this runs (the sweep terminalized it),
        so this only concerns NOTIFYING the agent. ``wake_delivered`` is flipped
        to 1 once the COGNITION dispatch returns ``Status.OK``; until then the
        row is re-swept and the wake retried.
        """
        # An uncertain original wake is not retryable absence. Reuse the
        # feature's existing bounded background-control owner, including the
        # synchronous enqueue edge before an ACK supervisor can exist.
        # A replacement feature instance must also respect the Agent's SAME
        # retained original producer, not just this instance's ACK lifetime.
        runtime_control = getattr(type(self.agent), "_raise_shutdown_control", None)
        if callable(runtime_control):
            runtime_control(self.agent, control_only=True)
        retained = vars(self).get("_owned_background_control")
        if retained is not None:
            raise retained
        # The wake must report when the restart actually COMPLETED, not when
        # this (possibly retried) dispatch runs — otherwise a cron-retried wake
        # would claim a later "landed at" time than the row/status event (#1819
        # codex P3). The sweep terminalizes before dispatch, so completed_at is
        # set; fall back to now only if it's somehow missing.
        completed_at = getattr(row, "completed_at", None) or datetime.now(
            timezone.utc
        ).isoformat()

        # No dispatcher to wake (headless host, test stub): nothing to deliver
        # to and no point retrying forever, so mark the wake delivered.
        # A supervisor from this process is already awaiting this row's
        # wake — don't enqueue a duplicate (avoids a wake storm while a
        # long cognition turn is still running).
        guards = self._restart_ack_guards()
        if row.id in guards:
            return None
        guards.add(row.id)
        release = self._restart_ack_release(row.id)
        from kestrel_sovereign._async_ownership import (
            OwnedTaskAdmission, await_owned_task,
        )
        from kestrel_sovereign.signals.dispatcher import SignalDispatcher
        from kestrel_sovereign.execution_custody import execution_terminal_error
        producer = OwnedTaskAdmission()
        acknowledgement = OwnedTaskAdmission()
        transferred = False
        handle = None

        # Stamp BEFORE the signal is handed over. ``enqueue_signal`` starts
        # the dispatch immediately, so every await after it — this write
        # included — is a point at which the woken turn may already be running
        # and reading this row. A stamp written afterwards races the very turn
        # it exists to inform: the same "recorded too late to be read" shape
        # as ``wake_delivered``, which is the whole of #2774.
        #
        # It therefore records the ATTEMPT. An enqueue that raises below
        # leaves the stamp standing, and that is the honest reading: '' still
        # means this sweep never tried to wake the row, which is the negative
        # evidence the ticket needs, while a failed handoff is logged and
        # leaves the row undelivered for the next sweep to retry.
        try:
            if not dispatcher_usable:
                await self._mark_wake_delivered(row)
                return None
            await self._mark_wake_dispatched(row)
            # A different row's original producer may have failed while this
            # stamp awaited storage. A reservation is not renewed authority.
            if callable(runtime_control):
                runtime_control(self.agent, control_only=True)
            retained = vars(self).get("_owned_background_control")
            if retained is not None:
                raise retained
            from kestrel_sovereign.signals.sources.restart import (
                build_signal_for_restart_completed,
            )
            signal = build_signal_for_restart_completed(
                row, target_agent=str(agent_id), completed_at=completed_at,
            )
            options = {"admission": producer} if isinstance(dispatcher, SignalDispatcher) else {}
            handle = dispatcher.enqueue_signal(signal, **options)
            if asyncio.iscoroutine(handle):
                handle = await handle
            waiter = getattr(handle, "wait", None)
            if not callable(waiter):
                await self._mark_wake_delivered(row)
                return None
            task = self._spawn_ack_supervisor(
                row, handle, release=release, admission=acknowledgement,
            )
            transferred = True
            return task
        except BaseException as e:
            from kestrel_sovereign.execution_custody import is_execution_control_error
            # Accepted-but-unreturned producer/ACK publication is not absence.
            # This async owner joins both originals without cancelling borrowed
            # dispatch, then publishes their strongest terminal evidence.
            borrowed = getattr(handle, "task", None)
            originals = tuple(dict.fromkeys(
                task for task in (acknowledgement.task, producer.task, borrowed)
                if isinstance(task, asyncio.Future)
            ))
            terminal = e
            for original in originals:
                outcome = await await_owned_task(original)
                finish = getattr(type(self.agent), "_finish_background_task", None)
                if callable(finish) and isinstance(original, asyncio.Task):
                    # Harvest the original source, never this observer's
                    # cancellation, before a replacement can borrow the row.
                    finish(self.agent, original)
                terminal = execution_terminal_error(
                    terminal, outcome.error, outcome.cancellation,
                    retain_originals=True, prefer_cancellation=True,
                    isolate_control_originals=True,
                )
            e = terminal
            self._remember_background_control(e)
            if not isinstance(e, Exception) or is_execution_control_error(e):
                raise e
            # A preaccept failure leaves the row retryable. An accepted ACK
            # writer may already have committed despite publication refusal;
            # only the durable row, not this observer error, determines retry.
            logger.warning(
                "restart sweep: wake admission or observation failed for %s: %s; "
                "later sweeps re-read the durable delivery receipt", row.id, e,
            )
            return None
        finally:
            if not transferred:
                release()

    def _spawn_ack_supervisor(self, row, handle, *, release=None, admission=None) -> asyncio.Task[Any]:
        """Await the ``restart.completed`` dispatch and flag ``wake_delivered``
        only once the wake has actually been DELIVERED (``Status.OK``). A failed
        or dropped wake leaves ``wake_delivered=0`` so a later sweep retries it
        (#1796/#1819). The row is already ``completed`` either way.

        ``COALESCED`` is deliberately NOT treated as delivered: the
        coalescing key is recorded BEFORE ``process_input`` runs, so a
        wake that fails inside the resuming turn still suppresses a fast
        retry as ``COALESCED``. Acking on that would falsely mark a
        wake that never produced a turn — so a coalesced retry just leaves
        ``wake_delivered=0`` until the coalescing window elapses and a real
        re-dispatch lands ``OK``.
        """

        self._restart_ack_guards()
        release = release if release is not None else self._restart_ack_release(row.id)
        borrowed = getattr(handle, "task", None)
        if not isinstance(borrowed, asyncio.Future):
            borrowed = None
        acknowledgement = None

        def dispatch_finished(source) -> None:
            from kestrel_sovereign._async_ownership import owned_task_error
            self._remember_background_control(owned_task_error(source))
            accepted_ack = acknowledgement if acknowledgement is not None else (
                admission.task if admission is not None else None
            )
            if accepted_ack is None or accepted_ack.done():
                release()

        if borrowed is not None:
            # The Task remains Agent-owned. This callback retains its terminal
            # evidence and guards retries even if our private ACK is withdrawn.
            borrowed.add_done_callback(dispatch_finished)

        async def _await_and_ack() -> None:
            from kestrel_sdk.signals import Status

            try:
                try:
                    result = await handle.wait()
                except BaseException as e:
                    from kestrel_sovereign.execution_custody import is_execution_control_error
                    self._remember_background_control(e)
                    if not isinstance(e, Exception) or is_execution_control_error(e):
                        raise
                    logger.warning(
                        "restart sweep: restart.completed wake for %s raised "
                        "(%s); wake stays undelivered for retry", row.id, e,
                    )
                    return
                status = getattr(result, "status", None)
                if status is not Status.OK:
                    logger.warning(
                        "restart sweep: restart.completed wake for %s did not "
                        "land (status=%s); wake stays undelivered for retry",
                        row.id, getattr(status, "value", status),
                    )
                    return
                await self._mark_wake_delivered(row)
            finally:
                if borrowed is None or borrowed.done():
                    release()

        # FEATURE-owned so ``Feature.shutdown()`` (runtime disable / boot
        # rollback / soft disable) cancels this in-flight ack. The agent-global
        # task set is only reaped at FULL agent shutdown, so an agent-only task
        # would outlive a disabled feature and later flag ``wake_delivered``
        # against torn-down state (kestrel-sovereign#2522 P2). Still
        # agent-tracked underneath, so full shutdown reaps it too.
        # ``!restart coordinator`` sweeps from inside a turn; this supervisor
        # awaits a wake that is a turn of its own, so it is never part of the
        # sweeping turn (#4023).
        from kestrel_sovereign.signals.delivery import detached_from_enclosing_turn
        try:
            with detached_from_enclosing_turn():
                acknowledgement = self._track_owned_background_task(
                    _await_and_ack(), name=f"restart_completed_ack:{row.id}",
                    admission=admission,
                )
        except BaseException:
            if borrowed is None:
                release()
            elif borrowed.done():
                dispatch_finished(borrowed)
            raise
        return acknowledgement

    async def _terminalize_completed(self, row, now: str) -> bool:
        """Mark a swept restart row ``completed`` and mirror the COGNITION
        wake with a chat-visible status event (#1551). Returns ``True`` only
        when the durable ``executing`` → ``completed`` write actually landed.

        Called BEFORE the wake is dispatched (#1819): the restart provably
        finished (a different process is running the sweep), so the row reaches
        a consistent ``completed`` state — with ``completed_at`` — before the
        wake turn can observe it, and the ``completed`` bubble paints first.

        The ``expected_current_status="executing"`` guard can legitimately
        fail to update a row — a concurrent sweep (``on_agent_ready`` racing
        the first cron tick) already terminalized it. Honour that result
        (#1801): only mutate the in-memory row and emit the ``completed``
        status event when the write landed. Mutating/emitting on a failed
        write would deliver a ``restart.completed`` wake claiming a terminal
        state the durable row never reached, leaving the request stuck
        ``executing`` with no ``completed`` status event — the exact
        inconsistency reported in #1801.
        """
        ok = await update_status(
            self._db, row.id,
            status="completed",
            status_reason="post-restart sweep observed agent re-init",
            completed_at=now,
            expected_current_status="executing",
        )
        if not ok:
            return False
        row.completed_at = now
        row.status = "completed"
        await self._emit_status_event(
            row, state="completed",
            status_reason="post-restart sweep observed agent re-init",
        )
        return True

    async def _mark_wake_delivered(self, row) -> None:
        """Flag the post-restart wake as delivered so it isn't re-dispatched.

        A failure here is NOT cosmetic and is not logged at DEBUG. The wake has
        already been consumed, so leaving ``wake_delivered = 0`` makes every
        later sweep rediscover the row and re-emit a completion wake the agent
        has already handled — the one-per-minute storm in #2738 — while the
        row reports negative evidence that contradicts its own consumer
        (#2774). Both the raising case and the silent no-op (a write that
        matched no row) are surfaced so the condition leaves a record rather
        than only symptoms. #2660 documents 2,045 signal_log writes lost to
        SQLite lock contention, so this is not a hypothetical trigger.
        """
        request_id = getattr(row, "id", "?")
        try:
            landed = await mark_wake_delivered(self._db, row.id)
        except Exception as e:
            from kestrel_sovereign.execution_custody import is_execution_control_error
            if is_execution_control_error(e):
                raise
            logger.warning(
                "restart sweep: failed to flag wake_delivered for %s: %s; "
                "until this write lands the next sweep will re-emit this "
                "completion wake", request_id, e,
            )
            return
        if not landed:
            logger.warning(
                "restart sweep: wake_delivered write for %s matched no row; "
                "until this write lands the next sweep will re-emit this "
                "completion wake", request_id,
            )
            return
        row.wake_delivered = True

    async def _mark_wake_dispatched(self, row) -> None:
        """Record the wake dispatch, before the signal is handed over (#2774).

        ``wake_delivered`` cannot answer "was a wake sent for this row" during
        the woken turn, because it is only set once that same turn returns OK.

        Best-effort by design: failing to record observability must never stop
        the wake itself, so this logs and continues. It does log, though —
        these columns exist to BE the record of a dispatch, and losing the
        write silently is the same asymmetry that made ``wake_delivered``
        untrustworthy in the first place.
        """
        request_id = getattr(row, "id", "?")
        dispatched_at = datetime.now(timezone.utc).isoformat()
        try:
            stamped = await mark_wake_dispatched(
                self._db, row.id,
                dispatched_at=dispatched_at,
                boot_id=_PROCESS_BOOT_ID,
            )
        except Exception as e:
            from kestrel_sovereign.execution_custody import is_execution_control_error
            if is_execution_control_error(e):
                raise
            logger.warning(
                "restart sweep: failed to record wake dispatch for %s: %s; "
                "the wake still fires, but this dispatch leaves no record",
                request_id, e,
            )
            return
        if not stamped:
            logger.warning(
                "restart sweep: wake dispatch stamp for %s matched no row; "
                "the wake still fires, but this dispatch leaves no record",
                request_id,
            )
            return
        row.wake_dispatched_at = dispatched_at
        row.wake_dispatch_boot_id = _PROCESS_BOOT_ID
        # Keep the in-memory row consistent with the durable count: a stale 0
        # here is what ``to_public_dict`` and the status events built from this
        # object mid-sweep would publish.
        row.wake_dispatch_count = (getattr(row, "wake_dispatch_count", 0) or 0) + 1
