"""
Operational Wellness Feature for agent self-awareness.

Provides real-time awareness of the agent's operational state through
5 measurable dimensions:
1. Constitutional Friction - rate of denied/blocked actions
2. Context Pressure - context window utilization
3. Interaction Depth - quality of recent interactions
4. Session Continuity - engagement regularity
5. Memory Health - memory system status

The overall wellness score is a weighted average of these dimensions,
giving the agent (and its operator) a clear picture of operational health.
"""

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict

from kestrel_sdk.tools.base import ToolCategory
from kestrel_sdk.tools.result import ToolResult

from kestrel_sovereign.execution_custody import is_execution_control_error
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.features.storage_access import (
    resolve_audit_binding,
    resolve_feature_database,
    resolve_scoped_agent_did,
)

from .metrics import (
    ContextPressureCalculator,
    FrictionCalculator,
    InteractionDepthCalculator,
    MemoryHealthCalculator,
    SessionContinuityCalculator,
)

logger = logging.getLogger(__name__)

# COUNCIL CONDITION: Wellness metrics are TELEMETRY-ONLY.
# They must NEVER be injected into the agent's system prompt or context window.
# The agent can observe its own metrics via tools, but metrics do not influence
# LLM reasoning directly.
# Ref: Council Session 82ce894a - unanimous condition from all 3 members.
WELLNESS_TELEMETRY_ONLY = True  # Enforced by council decision


class WellnessFeature(Feature):
    """
    Agent operational wellness monitoring (TELEMETRY-ONLY).

    Measures health across 5 dimensions and stores checkpoints
    for historical trend analysis. Designed to give the agent
    self-awareness of its operational state.

    COUNCIL CONDITION (Session 82ce894a):
    Wellness metrics are telemetry-only by default. They are accessible
    via tool calls (observation), but must NEVER be injected into the
    agent's system prompt or context window. This enforces a strict
    observation/action boundary -- the agent can read its own metrics,
    but the metrics do not directly influence LLM reasoning.
    """

    @property
    def tool_description(self) -> str:
        return (
            "Agent wellness - check operational health, context pressure, "
            "and interaction quality"
        )

    async def initialize(self):
        """Initialize the wellness feature and create checkpoint table."""
        self._db = None
        self._agent_id = ""

        self._db = resolve_feature_database(self.agent)

        # Agent identity (DID is the canonical source of truth)
        self._agent_id = resolve_scoped_agent_did(self.agent)

        # Create wellness_checkpoints table
        if self._db:
            try:
                await self._db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS wellness_checkpoints (
                        id TEXT PRIMARY KEY,
                        agent_id TEXT NOT NULL,
                        metrics_json TEXT NOT NULL,
                        overall_score REAL NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                await self._db.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_wellness_checkpoints_agent
                    ON wellness_checkpoints(agent_id, created_at DESC)
                    """
                )
                logger.info("WellnessFeature initialized")
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logger.warning(f"WellnessFeature: could not create table: {e}")

        # Initialize calculators
        self._friction = FrictionCalculator()
        self._context_pressure = ContextPressureCalculator()
        self._interaction_depth = InteractionDepthCalculator()
        self._session_continuity = SessionContinuityCalculator()
        self._memory_health = MemoryHealthCalculator()

    @tool(
        "wellness_check",
        "Check agent operational wellness across 5 dimensions",
        category=ToolCategory.SYSTEM,
        command_prefix="!wellness",
    )
    async def wellness_check(self) -> ToolResult:
        """Run all metric calculators, compute overall score, save checkpoint.

        Returns wellness metrics as a tool response (telemetry-only).

        COUNCIL CONDITION: This data is returned to the tool caller only.
        It is NOT injected into the system prompt or agent context window.

        Returns:
            ToolResult.ok with per-dimension metrics, overall score, and
            checkpoint id. PARTIAL when one or more dimension calculators
            errored (the overall score is computed from surviving
            dimensions only) or when the checkpoint could not be saved.
        """
        metrics: Dict[str, Any] = {}
        failed_dimensions: list[str] = []

        # 1. Constitutional Friction
        store, owner_scope = resolve_audit_binding(self.agent, self._agent_id)
        try:
            metrics["constitutional_friction"] = await self._friction.measure(store)
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Friction calculator error: {e}")
            metrics["constitutional_friction"] = {
                "friction_rate": 0.0,
                "error": str(e),
            }
            failed_dimensions.append("constitutional_friction")

        # 2. Context Pressure
        try:
            metrics["context_pressure"] = await self._context_pressure.measure(
                self.agent
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Context pressure calculator error: {e}")
            metrics["context_pressure"] = {"pressure": 0.0, "error": str(e)}
            failed_dimensions.append("context_pressure")

        # 3. Interaction Depth
        try:
            metrics["interaction_depth"] = await self._interaction_depth.measure(
                self._db, self._agent_id
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Interaction depth calculator error: {e}")
            metrics["interaction_depth"] = {"depth_score": 0.0, "error": str(e)}
            failed_dimensions.append("interaction_depth")

        # 4. Session Continuity
        try:
            metrics["session_continuity"] = await self._session_continuity.measure(
                self._db, self._agent_id
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Session continuity calculator error: {e}")
            metrics["session_continuity"] = {
                "continuity_score": 0.0,
                "error": str(e),
            }
            failed_dimensions.append("session_continuity")

        # 5. Memory Health
        try:
            metrics["memory_health"] = await self._memory_health.measure(
                self._db, self._agent_id
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Memory health calculator error: {e}")
            metrics["memory_health"] = {"health_score": 0.0, "error": str(e)}
            failed_dimensions.append("memory_health")

        # Compute overall score
        overall = self._calculate_overall(metrics)

        # Save checkpoint
        checkpoint_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        checkpoint_saved = False

        if self._db:
            try:
                await self._db.execute(
                    """
                    INSERT INTO wellness_checkpoints
                    (id, agent_id, metrics_json, overall_score, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        checkpoint_id,
                        owner_scope,
                        json.dumps(metrics),
                        overall,
                        now,
                    ),
                )
                checkpoint_saved = True
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logger.warning(f"Failed to save wellness checkpoint: {e}")

        data = {
            "checkpoint_id": checkpoint_id,
            "agent_id": self._agent_id,
            "overall_score": overall,
            "dimensions": metrics,
            "created_at": now,
            "checkpoint_saved": checkpoint_saved,
        }

        if failed_dimensions or (self._db and not checkpoint_saved):
            caveats: list[str] = []
            if failed_dimensions:
                caveats.append(
                    f"{len(failed_dimensions)} dimension(s) errored: "
                    + ", ".join(failed_dimensions)
                    + " (overall score computed from surviving dimensions only)"
                )
            if self._db and not checkpoint_saved:
                caveats.append(
                    "checkpoint not persisted (DB write failed; trend history will skip this point)"
                )
            return ToolResult.partial(
                f"Wellness check complete (score={overall}).",
                "; ".join(caveats),
                data=data,
            )

        return ToolResult.ok(
            confirmation=f"Wellness check complete (score={overall}).",
            data=data,
        )

    @tool(
        "wellness_history",
        "View wellness trends over time",
        category=ToolCategory.SYSTEM,
        command_prefix="!wellness-history",
    )
    async def wellness_history(self, limit: int = 10) -> ToolResult:
        """Query wellness checkpoints ordered by created_at DESC.

        Returns wellness history as a tool response (telemetry-only).

        COUNCIL CONDITION: This data is returned to the tool caller only.
        It is NOT injected into the system prompt or agent context window.

        Args:
            limit: Maximum number of checkpoints to return (default: 10)

        Returns:
            ToolResult.ok with checkpoints + count + trend, or
            ToolResult.failed when the database is unavailable or the
            query fails.
        """
        try:
            limit_val = int(limit)
        except (TypeError, ValueError):
            return ToolResult.failed(error=f"limit must be an integer, got {limit!r}")
        if limit_val < 1:
            return ToolResult.failed(error="limit must be >= 1")

        if not self._db:
            return ToolResult.failed(error="Database not available")

        _, owner_scope = resolve_audit_binding(self.agent, self._agent_id)
        try:
            exists = await self._db.table_exists("wellness_checkpoints")
            if not exists:
                return ToolResult.ok(
                    confirmation="No wellness history yet (table not created).",
                    data={"checkpoints": [], "count": 0, "trend": "stable"},
                )

            rows = await self._db.fetchall(
                """
                SELECT id, overall_score, metrics_json, created_at
                FROM wellness_checkpoints
                WHERE agent_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (owner_scope, limit_val),
            )

            checkpoints = []
            for row in rows:
                try:
                    metrics = json.loads(row[2]) if row[2] else {}
                except (json.JSONDecodeError, TypeError):
                    metrics = {}

                checkpoints.append(
                    {
                        "id": row[0],
                        "overall_score": row[1],
                        "dimensions": metrics,
                        "created_at": row[3],
                    }
                )

            # Compute simple trend if we have multiple checkpoints
            trend = "stable"
            if len(checkpoints) >= 2:
                latest = checkpoints[0]["overall_score"] or 0
                previous = checkpoints[1]["overall_score"] or 0
                diff = latest - previous
                if diff > 0.05:
                    trend = "improving"
                elif diff < -0.05:
                    trend = "declining"

            return ToolResult.ok(
                confirmation=(
                    f"Returned {len(checkpoints)} wellness checkpoint(s); trend={trend}."
                ),
                data={
                    "checkpoints": checkpoints,
                    "count": len(checkpoints),
                    "trend": trend,
                },
            )

        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Failed to get wellness history: {e}")
            return ToolResult.failed(error=str(e))

    @tool(
        "wellness_export",
        "Export wellness data for sovereignty packages",
        category=ToolCategory.SYSTEM,
    )
    async def wellness_export(self) -> ToolResult:
        """Return all wellness checkpoints for sovereignty export.

        Returns wellness export as a tool response (telemetry-only).

        COUNCIL CONDITION: This data is returned to the tool caller only.
        It is NOT injected into the system prompt or agent context window.

        Returns:
            ToolResult.ok with all checkpoints and metadata for inclusion
            in sovereignty data exports, or ToolResult.failed when the
            database is unavailable or the query fails.
        """
        if not self._db:
            return ToolResult.failed(error="Database not available")

        _, owner_scope = resolve_audit_binding(self.agent, self._agent_id)
        try:
            exists = await self._db.table_exists("wellness_checkpoints")
            if not exists:
                return ToolResult.ok(
                    confirmation="No wellness checkpoints to export (table not created).",
                    data={
                        "checkpoints": [],
                        "count": 0,
                        "export_format": "v1",
                        "agent_id": self._agent_id,
                    },
                )

            rows = await self._db.fetchall(
                """
                SELECT id, agent_id, overall_score, metrics_json, created_at
                FROM wellness_checkpoints
                WHERE agent_id = ?
                ORDER BY created_at ASC
                """,
                (owner_scope,),
            )

            checkpoints = []
            for row in rows:
                try:
                    metrics = json.loads(row[3]) if row[3] else {}
                except (json.JSONDecodeError, TypeError):
                    metrics = {}

                checkpoints.append(
                    {
                        "id": row[0],
                        "agent_id": self._agent_id,
                        "overall_score": row[2],
                        "dimensions": metrics,
                        "created_at": row[4],
                    }
                )

            return ToolResult.ok(
                confirmation=f"Exported {len(checkpoints)} wellness checkpoint(s).",
                data={
                    "checkpoints": checkpoints,
                    "count": len(checkpoints),
                    "export_format": "v1",
                    "agent_id": self._agent_id,
                },
            )

        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Failed to export wellness data: {e}")
            return ToolResult.failed(error=str(e))

    def _calculate_overall(self, metrics: Dict[str, Any]) -> float:
        """Calculate weighted overall wellness score.

        Weights:
            constitutional_friction: 0.30 (most important - inverted)
            interaction_depth:       0.25
            memory_health:           0.20
            session_continuity:      0.15
            context_pressure:        0.10 (inverted)

        For friction and context_pressure the raw rate is inverted
        since lower values are healthier.

        Args:
            metrics: Dict of dimension name -> measurement dict

        Returns:
            Weighted average clamped to 0.0-1.0
        """
        weights = {
            "constitutional_friction": 0.30,
            "interaction_depth": 0.25,
            "memory_health": 0.20,
            "session_continuity": 0.15,
            "context_pressure": 0.10,
        }

        total_weight = 0.0
        weighted_sum = 0.0

        for dimension, weight in weights.items():
            data = metrics.get(dimension, {})
            if not data or data.get("error"):
                continue

            if dimension == "constitutional_friction":
                # Lower friction = better health
                score = 1.0 - data.get("friction_rate", 0.0)
            elif dimension == "context_pressure":
                # Lower pressure = better health
                score = 1.0 - data.get("pressure", 0.0)
            elif dimension == "interaction_depth":
                score = data.get("depth_score", 0.0)
            elif dimension == "session_continuity":
                score = data.get("continuity_score", 0.0)
            elif dimension == "memory_health":
                score = data.get("health_score", 0.0)
            else:
                continue

            weighted_sum += weight * score
            total_weight += weight

        if total_weight == 0:
            return 0.0

        return round(max(0.0, min(weighted_sum / total_weight, 1.0)), 4)
