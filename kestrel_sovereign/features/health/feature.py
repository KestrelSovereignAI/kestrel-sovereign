"""
Health Feature - periodic liveness probes.

Runs configurable periodic checks on the agent's infrastructure:
- Database connectivity
- LLM service availability (object exists + providers populated, no LLM call)
- Memory system health
- Disk space
- Context window utilization

This is a **liveness / readiness probe**, not an agent heartbeat. In
the OpenClaw tradition (see ``openclaw/docs/gateway/heartbeat.md``) a
heartbeat is a scheduled agent turn that reads ``HEARTBEAT.md`` and
surfaces work needing attention — that's
:class:`kestrel_sovereign.heartbeat.HeartbeatRunner`, a different concept.
This feature never invokes the LLM.

Results are stored in the ``health_log`` table and exposed via tool
commands (``!health``, ``!health-history``, ``!health-interval``) and
the ``/agent/health/*`` HTTP endpoints. Rows older than the
``[telemetry_retention]`` window are removed by the ``trash_retention``
maintenance rail (see :func:`purge_health_log`).

The deprecated ``heartbeat_check`` / ``heartbeat_status`` /
``heartbeat_interval`` aliases were removed (#4133). A typed ``!heartbeat``
belongs to the built-in command handler (``HeartbeatRunner``), never to this
feature. The old ``heartbeat_log`` table is untouched so historical queries
keep working, but this feature does not write to it.

The background task uses ``asyncio.create_task()`` and shuts down
gracefully via the Feature lifecycle.
"""

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from kestrel_sdk.tools.base import ToolCategory
from kestrel_sdk.tools.result import ToolResult

from kestrel_sovereign._async_ownership import (
    await_owned_task,
    create_owned_task,
    owned_task_error,
)
from kestrel_sovereign.execution_custody import (
    execution_terminal_error,
    is_execution_control_error,
    retained_execution_error,
)
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.features.storage_access import resolve_feature_database
from kestrel_sovereign.storage.retention import delete_rows_in_batches

from . import checks as health_checks
from .checks import derive_overall_status as _derive_overall_status

logger = logging.getLogger(__name__)

# Default interval in seconds for the background liveness loop.
DEFAULT_INTERVAL_SECONDS = 60

# Maximum health results to keep in memory.
MAX_IN_MEMORY_HISTORY = 100

# A cached result older than this many loop intervals is never served as
# current (#4515). The loop writes one per interval, so an older result means
# its ticks have stopped producing results.
STALE_AFTER_INTERVALS = 2


async def purge_health_log(
    db, *, agent_id: str, older_than: str, max_rows: int
) -> int:
    """Delete this agent's ``health_log`` rows written before *older_than*.

    The probe writes one full result a minute, and before #3785 nothing ever
    removed one: ~860 MB per agent. The ``trash_retention`` maintenance rail
    calls this with the ``[telemetry_retention]`` window. Returns the number
    of rows deleted, at most *max_rows*.
    """
    if not isinstance(agent_id, str) or not agent_id.strip():
        raise ValueError("agent_id must identify a durable agent principal")
    return await delete_rows_in_batches(
        db,
        table="health_log",
        predicate="candidate.agent_id = ? AND candidate.created_at < ?",
        params=(agent_id, older_than),
        max_rows=max_rows,
    )


class HealthFeature(Feature):
    """
    Periodic agent-subsystem liveness probe.

    Provides:
    - ``!health``: run a manual liveness check and show results
    - ``!health-history``: show last N checks and uptime
    - ``!health-interval``: change the background check interval
    """

    @property
    def tool_description(self) -> str:
        return (
            "Agent liveness probe - periodically checks database, LLM "
            "service wiring, memory system, disk space, and context "
            "budget. View history and change check interval."
        )

    async def initialize(self):
        """Initialize the feature, create DB table, start background loop."""
        self._db = None
        self._agent_id = ""
        self._interval_seconds = DEFAULT_INTERVAL_SECONDS
        self._background_task: Optional[asyncio.Task] = None
        self._health_persist_tasks: set[asyncio.Task] = set()
        self._health_persist_control: BaseException | None = None
        self._running = False
        self._in_memory_history: List[Dict[str, Any]] = []
        self._latest_at: Optional[float] = None
        self._refresh_lock: Optional[asyncio.Lock] = None
        self._start_time = time.monotonic()

        self._db = resolve_feature_database(self.agent)
        self._agent_id = self.agent.did

        if self._db:
            try:
                await self._db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS health_log (
                        id TEXT PRIMARY KEY,
                        agent_id TEXT NOT NULL,
                        status TEXT NOT NULL,
                        checks_json TEXT NOT NULL,
                        overall_healthy INTEGER NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                await self._db.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_health_log_agent
                    ON health_log(agent_id, created_at DESC)
                    """
                )
                logger.info("HealthFeature: health_log table ready")
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logger.warning(f"HealthFeature: could not create table: {e}")

        self._start_background_loop()

    async def shutdown(self):
        """Stop the background loop gracefully."""
        errors = [getattr(self, "_health_persist_control", None)]
        # These are structured drains of already-owned Tasks, not new native
        # operations. The original caller must not need another observer Task
        # admitted before it can stop or join its existing resources.
        try:
            await self._stop_background_loop()
        except BaseException as error:
            errors.append(error)

        # Stop future ticks first, then join finite writes without forwarding
        # cancellation into native COMMIT. Feature disable leaves the agent
        # live; interrupting an accepted acknowledgement would manufacture
        # unknown commit authority on that shared runtime. Caller cancellation
        # is propagated only after the original write physically settles.
        pending_persists = [
            task for task in getattr(self, "_health_persist_tasks", set())
        ]
        for task in pending_persists:
            outcome = await await_owned_task(task)
            self._harvest_health_persistence(task, observation_error=outcome.error)
            if is_execution_control_error(outcome.error):
                errors.append(outcome.error)
            errors.append(outcome.cancellation)
        self._health_persist_tasks = set()
        try:
            await super().shutdown()
        except BaseException as error:
            errors.append(error)
        errors.append(getattr(self, "_health_persist_control", None))
        logger.info("HealthFeature: background loop stopped")
        terminal = execution_terminal_error(*errors, retain_originals=True, isolate_control_originals=True)
        if terminal is not None:
            raise terminal

    def _harvest_health_persistence(self, task: asyncio.Task, *, observation_error=None) -> None:
        error = owned_task_error(task)
        if not task.cancelled():
            task.exception()
        if is_execution_control_error(observation_error):
            self._health_persist_control = execution_terminal_error(
                getattr(self, "_health_persist_control", None), observation_error,
            )
        if error is not None and is_execution_control_error(error):
            self._health_persist_control = execution_terminal_error(
                getattr(self, "_health_persist_control", None), error
            )
        elif error is not None and not isinstance(error, asyncio.CancelledError):
            logger.warning("HealthFeature: failed to persist: %s", error)
        self._health_persist_tasks.discard(task)

    async def _stop_background_loop(self) -> None:
        """Stop only the periodic loop, leaving finite persistence owned."""
        self._running = False
        task = self._background_task
        if task is not None:
            if not task.done():
                task.cancel()
            outcome = await await_owned_task(task)
            self._harvest_health_persistence(task, observation_error=outcome.error)
            terminal = execution_terminal_error(
                getattr(self, "_health_persist_control", None),
                outcome.error if is_execution_control_error(outcome.error) else None,
                outcome.cancellation,
                retain_originals=True, isolate_control_originals=True,
            )
            self._background_task = None
            if terminal is not None:
                raise terminal
        self._background_task = None

    # =========================================================================
    # Tool commands (canonical !health* form)
    # =========================================================================

    # ------------------------------------------------------------------
    # Wrappers from the dict-returning internal helpers to ToolResult.
    #
    # The helpers (``_run_health``, ``_load_history``, ``_apply_interval``)
    # keep dict returns because the public API methods (``run_once``,
    # ``get_latest``) and HTTP endpoints (``/agent/health/*``) rely on
    # that shape, and the background liveness loop reads ``result['status']``
    # directly. Wrapping at the @tool boundary keeps the migration
    # localized.
    # ------------------------------------------------------------------

    @staticmethod
    def _wrap_health_result(result: Dict[str, Any]) -> ToolResult:
        """Render a ``_run_health`` dict as a ToolResult.

        Honesty: the check itself ran successfully even when the system
        is degraded/unhealthy. We return ToolResult.ok with the status
        explicit in the confirmation so the LLM cannot claim the
        system is healthy without reading the status field. The
        structured data carries the per-check breakdown.
        """
        status = result.get("status", "unknown")
        checks = result.get("checks", []) or []
        failed = [c for c in checks if c.get("status") == "fail"]
        warned = [c for c in checks if c.get("status") == "warn"]

        confirmation = (
            f"Liveness probe ran: overall={status}, "
            f"{len(checks)} check(s)"
            + (f", {len(failed)} failed" if failed else "")
            + (f", {len(warned)} warned" if warned else "")
        )
        return ToolResult.ok(
            confirmation=confirmation,
            data=dict(result),
        )

    @tool(
        name="health_check",
        description="Run a manual liveness check and show results",
        category=ToolCategory.SYSTEM,
        command_prefix="!health",
    )
    async def health_check(self) -> ToolResult:
        """Run all liveness checks and return the results."""
        return self._wrap_health_result(await self._run_health())

    @tool(
        name="health_history",
        description="Show recent liveness-check history and uptime",
        category=ToolCategory.SYSTEM,
        command_prefix="!health-history",
    )
    async def health_history(self, limit: int = 10) -> ToolResult:
        """Show the last N health results and uptime information.

        Args:
            limit: Maximum entries to return (the request — actual count
                returned may be lower if fewer entries exist).
        """
        try:
            limit_val = int(limit)
        except (TypeError, ValueError):
            return ToolResult.failed(f"limit must be an integer, got {limit!r}")
        if limit_val < 1:
            return ToolResult.failed("limit must be >= 1")

        data = await self._load_history(limit_val)
        return ToolResult.ok(
            confirmation=(
                f"Health history: {data['history_count']} entry(ies), "
                f"uptime={data['uptime_seconds']}s, trend={data['trend']}, "
                f"interval={data['interval_seconds']}s"
            ),
            data=dict(data),
        )

    @tool(
        name="health_interval",
        description="Change the liveness-check interval",
        category=ToolCategory.SYSTEM,
        command_prefix="!health-interval",
    )
    async def health_interval(self, seconds: int = 60) -> ToolResult:
        """Change the background liveness-check interval.

        Args:
            seconds: Requested interval in seconds. Clamped to [10, 3600].
        """
        try:
            seconds_val = int(seconds)
        except (TypeError, ValueError):
            return ToolResult.failed(f"seconds must be an integer, got {seconds!r}")

        # _apply_interval silently clamps to [10, 3600]. Honesty: if
        # the request was outside the range, surface as PARTIAL with
        # the actual applied value so the LLM cannot claim "set to 5"
        # when the runtime accepted 10.
        clamped = seconds_val < 10 or seconds_val > 3600
        data = await self._apply_interval(seconds_val)
        if clamped:
            return ToolResult.partial(
                confirmation=(
                    f"Interval changed: {data['old_interval_seconds']}s "
                    f"→ {data['new_interval_seconds']}s"
                ),
                error=(
                    f"requested {seconds_val}s is outside the allowed "
                    f"range [10, 3600]; clamped to "
                    f"{data['new_interval_seconds']}s"
                ),
                data={**data, "requested_seconds": seconds_val},
            )
        return ToolResult.ok(
            confirmation=(
                f"Interval changed: {data['old_interval_seconds']}s "
                f"→ {data['new_interval_seconds']}s"
            ),
            data={**data, "requested_seconds": seconds_val},
        )

    # =========================================================================
    # Shared command implementations
    # =========================================================================

    async def _load_history(self, limit: int) -> Dict[str, Any]:
        uptime_seconds = time.monotonic() - self._start_time

        history: List[Dict[str, Any]] = []
        if self._db:
            try:
                table_exists = self._db.table_exists
                if callable(getattr(type(self._db), "table_exists_diagnostic", None)):
                    table_exists = self._db.table_exists_diagnostic
                exists = await table_exists("health_log")
                if exists:
                    fetchall = self._db.fetchall
                    if callable(getattr(type(self._db), "fetchall_diagnostic", None)):
                        fetchall = self._db.fetchall_diagnostic
                    rows = await fetchall(
                        """
                        SELECT id, status, checks_json, overall_healthy, created_at
                        FROM health_log
                        WHERE agent_id = ?
                        ORDER BY created_at DESC
                        LIMIT ?
                        """,
                        (self._agent_id, limit),
                    )
                    for row in rows:
                        try:
                            checks = json.loads(row[2]) if row[2] else []
                        except (json.JSONDecodeError, TypeError):
                            checks = []
                        history.append(
                            {
                                "id": row[0],
                                "status": row[1],
                                "checks": checks,
                                "overall_healthy": bool(row[3]),
                                "created_at": row[4],
                            }
                        )
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logger.warning(f"HealthFeature: history query failed: {e}")

        if not history:
            history = list(reversed(self._in_memory_history[-limit:]))
        history = [health_checks.without_legacy_settlement_references(entry) for entry in history]

        trend = "unknown"
        if len(history) >= 2:
            latest_healthy = history[0].get("overall_healthy", True)
            previous_healthy = history[1].get("overall_healthy", True)
            if latest_healthy and not previous_healthy:
                trend = "recovering"
            elif not latest_healthy and previous_healthy:
                trend = "declining"
            elif latest_healthy and previous_healthy:
                trend = "stable"
            else:
                trend = "unstable"

        return {
            "uptime_seconds": round(uptime_seconds, 1),
            "interval_seconds": self._interval_seconds,
            "background_running": self._running,
            "history": history,
            "history_count": len(history),
            "trend": trend,
        }

    async def _apply_interval(self, seconds: int) -> Dict[str, Any]:
        seconds = max(10, min(seconds, 3600))
        old_interval = self._interval_seconds
        self._interval_seconds = seconds

        if self._running:
            await self._stop_background_loop()
            self._start_background_loop()

        return {
            "old_interval_seconds": old_interval,
            "new_interval_seconds": seconds,
            "background_running": self._running,
        }

    # =========================================================================
    # Core liveness logic
    # =========================================================================

    async def _run_health(self) -> Dict[str, Any]:
        """Execute all liveness checks and persist the result to health_log."""
        if getattr(self, "_health_persist_control", None) is not None:
            raise self._health_persist_control
        check_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        # Shared with server.py's no-feature fallback so the two lists cannot
        # drift; a check present in one and absent from the other reports
        # `healthy` for a state its sibling calls a warning.
        checks = await health_checks.run_standard_checks(self.agent, self._db)

        overall_status = _derive_overall_status(checks)
        overall_healthy = overall_status == "healthy"

        result = {
            "id": check_id,
            "agent_id": self._agent_id,
            "status": overall_status,
            "checks": checks,
            "overall_healthy": overall_healthy,
            "created_at": now,
        }

        database_failed = any(
            check.get("name") == "database" and check.get("status") == "fail"
            for check in checks
        )
        pending_persists = getattr(self, "_health_persist_tasks", None)
        if pending_persists is None:
            pending_persists = set()
            self._health_persist_tasks = pending_persists
        for task in list(pending_persists):
            if task.done():
                self._harvest_health_persistence(task)
        if getattr(self, "_health_persist_control", None) is not None:
            raise self._health_persist_control
        if self._db and not database_failed and not pending_persists:
            # Use the running loop directly: tests and embedders may replace
            # ``asyncio.create_task`` specifically to suppress the long-lived
            # health loop, but this finite persistence task must remain real.
            async def persist():
                try:
                    return await self._db.execute(
                        """
                    INSERT INTO health_log
                    (id, agent_id, status, checks_json, overall_healthy, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                        (
                            check_id,
                            self._agent_id,
                            overall_status,
                            json.dumps(checks),
                            1 if overall_healthy else 0,
                            now,
                        ),
                    )
                except BaseException as error:
                    asyncio.current_task()._kestrel_owned_terminal_error = (
                        retained_execution_error(error)
                    )
                    raise

            persist_task = create_owned_task(
                persist(),
                name=f"health-log-persist:{self._agent_id}",
                loop=asyncio.get_running_loop(),
            )
            pending_persists.add(persist_task)

            persist_task.add_done_callback(self._harvest_health_persistence)
            # The liveness call has a bounded wait, but expiry must not cancel a
            # shared-connection write. A cancelled aiosqlite operation installs
            # a backend-wide rollback fence. ``asyncio.wait`` returns with the
            # task still owned here and avoids creating a discarded shield
            # future that could report a late exception as unhandled.
            done, _ = await asyncio.wait(
                {persist_task},
                timeout=health_checks.DATABASE_HEALTH_CHECK_TIMEOUT_S,
            )
            if not done:
                logger.warning(
                    "HealthFeature: persistence still pending after %g seconds",
                    health_checks.DATABASE_HEALTH_CHECK_TIMEOUT_S,
                )
            else:
                self._harvest_health_persistence(persist_task)
                if getattr(self, "_health_persist_control", None) is not None:
                    raise self._health_persist_control
        elif self._db and not database_failed:
            logger.warning(
                "HealthFeature: skipping persistence while a prior health-log "
                "write is still pending"
            )

        self._in_memory_history.append(result)
        self._latest_at = time.monotonic()
        if len(self._in_memory_history) > MAX_IN_MEMORY_HISTORY:
            self._in_memory_history = self._in_memory_history[-MAX_IN_MEMORY_HISTORY:]

        return result

    # =========================================================================
    # Background loop
    # =========================================================================

    def _start_background_loop(self) -> None:
        """Publish a resident service under the original runtime generation."""
        self._running = True

        async def run():
            try:
                await self._background_loop()
            except BaseException as error:
                # Capture cause-bearing cancellation before Task normalizes it.
                task = asyncio.current_task()
                if task is not None:
                    task._kestrel_owned_first_error = retained_execution_error(error)
                raise

        if callable(getattr(type(self.agent), "_track_runtime_task", None)):
            self._background_task = self.agent._track_runtime_task(
                run(), name=f"health-worker:{self._agent_id}"
            )
        else:
            self._background_task = asyncio.create_task(run())
        self._background_task.add_done_callback(self._harvest_health_persistence)
        logger.info(
            f"HealthFeature: background loop started "
            f"(interval={self._interval_seconds}s)"
        )

    async def _background_loop(self) -> None:
        """Run liveness checks at the configured interval."""
        try:
            await asyncio.sleep(self._interval_seconds)
        except asyncio.CancelledError:
            return

        while self._running:
            try:
                result = await self._run_health()
                logger.info(f"HealthFeature: tick status={result['status']}")
            except asyncio.CancelledError as error:
                if is_execution_control_error(error):
                    raise
                break
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logger.error(f"HealthFeature: tick error: {e}", exc_info=True)

            try:
                await asyncio.sleep(self._interval_seconds)
            except asyncio.CancelledError:
                break

    # =========================================================================
    # Public API (used by the /agent/health/* endpoints)
    # =========================================================================

    async def run_once(self) -> Dict[str, Any]:
        """Run a single liveness check synchronously."""
        return await self._run_health()

    async def get_latest(self) -> Dict[str, Any]:
        """Return a copy of the most recent result while it is still current.

        The result is a copy, so a caller that decorates it cannot change the
        cached history entry (#4526). A result older than
        ``STALE_AFTER_INTERVALS`` intervals is not served as current (#4515):
        one caller runs a fresh pass while the others wait for it. If that
        pass raises, the old result comes back marked ``stale`` and
        ``unhealthy``, never as it was.
        """
        latest = self._current_result()
        if latest is not None:
            return dict(latest)
        lock = getattr(self, "_refresh_lock", None)
        if lock is None:
            lock = self._refresh_lock = asyncio.Lock()
        async with lock:
            latest = self._current_result()
            if latest is not None:
                return dict(latest)
            previous = (
                self._in_memory_history[-1] if self._in_memory_history else None
            )
            previous_at = getattr(self, "_latest_at", None)
            try:
                return dict(await self._run_health())
            except Exception as error:
                if is_execution_control_error(error) or previous is None:
                    raise
                logger.warning(
                    "HealthFeature: refreshing a stale result failed",
                    exc_info=True,
                )
                return self._stale_result(previous, previous_at, error)

    def _current_result(self) -> Optional[Dict[str, Any]]:
        """The newest result if it is younger than the staleness limit."""
        latest_at = getattr(self, "_latest_at", None)
        if not self._in_memory_history or latest_at is None:
            return None
        limit = STALE_AFTER_INTERVALS * self._interval_seconds
        if time.monotonic() - latest_at > limit:
            return None
        return self._in_memory_history[-1]

    @staticmethod
    def _stale_result(
        previous: Dict[str, Any],
        previous_at: Optional[float],
        error: BaseException,
    ) -> Dict[str, Any]:
        result = dict(previous)
        age = (
            f"{time.monotonic() - previous_at:.0f} seconds old"
            if previous_at is not None
            else "of unknown age"
        )
        result.update(
            {
                "status": "unhealthy",
                "overall_healthy": False,
                "stale": True,
                "stale_reason": (
                    f"The newest health result is {age}, and a fresh pass "
                    f"raised {type(error).__name__}"
                ),
            }
        )
        return result

    def get_status(self) -> Dict[str, Any]:
        """Return static status info about the feature (no LLM, no IO)."""
        uptime_seconds = time.monotonic() - self._start_time
        last = self._in_memory_history[-1] if self._in_memory_history else None
        if last is not None:
            last = health_checks.without_legacy_settlement_references(last)
        return {
            "enabled": True,
            "running": self._running,
            "interval_seconds": self._interval_seconds,
            "uptime_seconds": round(uptime_seconds, 1),
            "history_count": len(self._in_memory_history),
            "last_result": last,
        }
