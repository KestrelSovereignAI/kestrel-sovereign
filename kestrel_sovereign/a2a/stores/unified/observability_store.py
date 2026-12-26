"""
Unified ObservabilityStore - Backend-Agnostic Telemetry.

Provides production debugging capabilities:
- Tool call logging with duration tracking
- Error logging with context
- Custom metrics
- Event querying for debugging

Works with both SQLite and PostgreSQL backends.
"""

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from pydantic import BaseModel

from kestrel_sovereign.a2a.stores.base import generate_id, json_dumps, json_loads
from kestrel_sovereign.a2a.stores.unified.base import UnifiedStoreBase
from kestrel_sovereign.execution_custody import execution_terminal_error
from kestrel_sovereign.llm.call_cost import (
    COST_DISAGREEMENT_USD,
    SPEND_BASES,
    CallCost,
    CostBasis,
)
from kestrel_sovereign.logging_config import exception_log_summary
from kestrel_sovereign.security.access_log import (
    private_capability_tool_name, redact_private_capability_tool_calls,
)
from kestrel_sovereign.storage.db.after_commit import call_after_backend_commit
from kestrel_sovereign.storage.db.interface import DatabaseBackend

logger = logging.getLogger(__name__)


class ObservabilityPurgeError(Exception):
    """One or more observability purge sweeps failed (#2673).

    The EPHEMERAL leak-purge contract is "leave no trace"; a sweep that could
    not run must never be reported as a clean zero. ``purge_observability_since``
    attempts *every* independent table sweep and then raises this if any of them
    failed, carrying both the per-table successes (``partial_counts``) and the
    per-table failures (``failures``) so the caller can retain each table's true
    outcome (``PURGED`` / ``CLEAN`` / ``FAILED``) instead of collapsing the
    failure into ``0``.
    """

    def __init__(
        self,
        partial_counts: dict[str, int],
        failures: dict[str, str],
    ) -> None:
        self.partial_counts: dict[str, int] = dict(partial_counts)
        self.failures: dict[str, str] = dict(failures)
        detail = ", ".join(f"{table}: {err}" for table, err in self.failures.items())
        super().__init__(
            f"observability purge failed for {list(self.failures)}: {detail}"
        )


MAX_TOOL_ARGS_JSON_BYTES = 2048
MAX_TOOL_ERROR_MESSAGE_CHARS = 1024

_SECRET_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "auth",
    "bearer",
    "client_secret",
    "cookie",
    "password",
    "private_key",
    "secret",
    "token",
}

# Placeholder written into content-bearing columns when the active privacy
# config forbids persisting user content (EPHEMERAL / ISOLATED / DEIDENTIFIED),
# or when the gate cannot apply it (#3920). The row itself still persists so
# counts/latency/status keep metering — only the payload is elided (F076).
_CONTENT_GATED_MARKER = "_privacy_gated"

# Returned by ``_current_privacy_config`` when the bound provider raises or
# returns no config. The active mode is then unknown, so every content gate
# elides. ``None`` stays reserved for "no provider bound", the legacy
# redact-and-cap path (#3920).
_POLICY_UNREADABLE = object()

# Set once the first unreadable policy has been logged at WARNING, so a
# provider that keeps failing does not log on every write (#3920).
_policy_unreadable_logged = threading.Event()


def _log_policy_unreadable(cause: str) -> None:
    """Log an unreadable privacy policy: once per process at WARNING."""
    if _policy_unreadable_logged.is_set():
        logger.debug("privacy_config_provider %s; eliding payload", cause)
        return
    _policy_unreadable_logged.set()
    logger.warning(
        "privacy_config_provider %s; eliding observability content until "
        "the privacy policy is readable",
        cause,
    )


@dataclass(frozen=True)
class _Elided:
    """A content field the privacy gate refused to persist; ``reason`` says why."""

    reason: str


# Lazy import of the PII redactor to avoid importing the privacy feature at
# module load time (mirrors storage.privacy_wrapper.get_anonymize_text).
_anonymize_text = None


def _get_anonymize_text():
    """Lazy-load the anonymize_text function to avoid circular imports."""
    global _anonymize_text
    if _anonymize_text is None:
        from kestrel_sovereign.features.privacy.pii_detector import anonymize_text

        _anonymize_text = anonymize_text
    return _anonymize_text


class ObservabilityEvent(BaseModel):
    """A single observability event."""

    event_id: str
    timestamp: Any  # datetime
    agent_name: str
    session_id: Optional[str]
    event_type: str  # 'tool_call', 'tool_response', 'agent_response', 'llm_call', 'error', 'metric'
    tool_name: Optional[str]
    duration_ms: Optional[int]
    success: bool
    error_message: Optional[str]
    metadata: dict[str, Any]


class LLMCallEvent(BaseModel):
    """Detailed LLM call event for observability."""

    event_id: str
    timestamp: Any
    agent_did: Optional[str] = None
    session_id: Optional[str]
    companion_id: Optional[str]
    user_id: Optional[str]
    provider: str
    model: str
    system_prompt_preview: Optional[str]  # First 200 chars
    user_prompt_preview: Optional[str]  # First 200 chars
    response_preview: Optional[str]  # First 200 chars
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    duration_ms: int
    success: bool
    error_message: Optional[str]
    # If tools were called. A stored elision or truncation marker reads back
    # as the only entry (see ``_tool_calls_from_column``).
    tool_calls: Optional[list[dict]]
    metadata: dict[str, Any]
    # The call's canonical cost (#4614), ``CallCost.to_dict()``. A row
    # recorded without one reads back ``unpriced`` with a reason, never $0.
    cost: dict[str, Any] = {}


@dataclass(frozen=True)
class ToolDispatchEntry:
    """Structured row for a model-requested tool/subagent dispatch.

    ``dispatch_id`` names the row; the writer assigns a fresh one when the
    caller has none. ``parent_dispatch_id`` is the ``dispatch_id`` of the
    dispatch this call ran inside: a feature subagent's own tool calls name
    the envelope that delegated to it (#3778), so "what did this agent call?"
    includes what it called through a subagent.
    """

    agent_did: str
    session_id: Optional[str]
    turn_id: str
    tool_name: str
    adapter: str
    args_redacted: Any
    result_status: str
    error_class: Optional[str]
    error_message: Optional[str]
    latency_ms: int
    result_size_bytes: Optional[int]
    dispatch_id: Optional[str] = None
    parent_dispatch_id: Optional[str] = None
    native_action: Optional[dict[str, Any]] = None


ToolCallLogEntry = ToolDispatchEntry


@dataclass(frozen=True)
class ToolDispatchAuditHealth:
    """This process's own ``a2a_tool_dispatches`` writes, for the health surface.

    Every audit write failed silently for three days once (#4002): a best-effort
    writer caught the error, and nothing an operator looks at counted it.
    ``last_success_at`` is when the last row committed: a row written inside
    a caller's transaction counts only once that transaction commits, and
    never if it rolls back. ``failures`` counts every write that raised since
    the store was built and never resets: a row lost earlier is still lost
    when a later one lands.
    """

    last_success_at: Optional[datetime]
    failures: int
    last_failure_at: Optional[datetime]
    last_error: Optional[str]


class ObservabilityStore(UnifiedStoreBase):
    """
    Backend-agnostic observability store.

    Replaces both SQLiteObservabilityStore and PostgresObservabilityStore
    with a single implementation that works with any DatabaseBackend.
    """

    def __init__(self, backend: DatabaseBackend, *, owns_backend: bool = True):
        """
        Initialize observability store with database backend.

        Args:
            backend: DatabaseBackend instance (SQLite or PostgreSQL)
        """
        super().__init__(backend, owns_backend=owns_backend)
        # Privacy gate for content-bearing payloads (F076). The agent binds a
        # callable returning the live ``PrivacyConfig`` via
        # :meth:`set_privacy_config_provider`; captured by reference so
        # mid-session privacy-mode flips are picked up automatically. ``None``
        # (tests, standalone use) means "no gating" — payloads persist as-is,
        # preserving the legacy behaviour.
        self._privacy_config_provider: Optional[Callable[[], Any]] = None
        self._dispatch_audit_last_success_at: Optional[datetime] = None
        self._dispatch_audit_failures = 0
        self._dispatch_audit_last_failure_at: Optional[datetime] = None
        self._dispatch_audit_last_error: Optional[str] = None

    @property
    def tool_dispatch_audit_health(self) -> ToolDispatchAuditHealth:
        """When a dispatch row last landed, and how many writes failed (#4002)."""
        return ToolDispatchAuditHealth(
            last_success_at=self._dispatch_audit_last_success_at,
            failures=self._dispatch_audit_failures,
            last_failure_at=self._dispatch_audit_last_failure_at,
            last_error=self._dispatch_audit_last_error,
        )

    def set_privacy_config_provider(
        self, provider: Optional[Callable[[], Any]]
    ) -> None:
        """Bind a callable returning the live ``PrivacyConfig`` (F076).

        Mirrors ``LLMService.set_force_local_only_provider`` (#1492): the
        observability sink is a layer boundary that persists tool-call
        arguments and metadata, so it must honour the agent's privacy mode
        just like ``PrivacyEnforcingStorage`` does for conversation content.
        """
        self._privacy_config_provider = provider

    def _current_privacy_config(self) -> Any:
        """Read the live privacy config.

        ``None`` means no provider is bound. A bound provider that raises, or
        returns no config, yields :data:`_POLICY_UNREADABLE`, never ``None``:
        a policy that cannot be read is not permission to keep content (#3920).
        """
        if self._privacy_config_provider is None:
            return None
        try:
            config = self._privacy_config_provider()
        except Exception as exc:  # noqa: BLE001 - never break logging on this
            # The exception text may echo content, so only its type is logged.
            _log_policy_unreadable(f"raised {type(exc).__name__}")
            return _POLICY_UNREADABLE
        if config is None:
            _log_policy_unreadable("returned no privacy config")
            return _POLICY_UNREADABLE
        return config

    def _privacy_gate(self, value: Any) -> Any:
        """Return ``value`` as the privacy mode lets it persist, or :class:`_Elided`.

        The one decision every content gate shares, so no field picks its own
        fallback (F076, #3920):

        - no provider bound: ``value`` unchanged (legacy redact-and-cap);
        - provider raised: elided, because the mode is unknown;
        - EPHEMERAL / ISOLATED / DEIDENTIFIED: elided; no raw content
          persists in these modes;
        - ANONYMOUS (``pii_redacted``): every string anonymized;
        - NORMAL / PUBLIC: ``value`` unchanged;
        - any other storage tier, or a failure while deciding or
          anonymizing: elided.
        """
        config = self._current_privacy_config()
        if config is None:
            return value
        if config is _POLICY_UNREADABLE:
            return _Elided("error")
        try:
            if (
                config.is_ephemeral()
                or config.uses_temp_storage()
                or config.requires_deidentification()
            ):
                return _Elided(config.storage)
            if config.requires_anonymization():
                return _anonymize_deep(value, _get_anonymize_text())
            if config.allows_persistent_storage():
                return value
            return _Elided(config.storage)
        except Exception as exc:  # noqa: BLE001 - fail closed to gated
            logger.debug(
                "privacy gate failed (%s); eliding payload", type(exc).__name__
            )
            return _Elided("error")

    def _privacy_gate_args_json(self, args: Any) -> str:
        """Serialize tool-call args for storage, honouring privacy mode (F076).

        An elided payload becomes ``{_CONTENT_GATED_MARKER: <reason>}``; the
        row still records counts/latency/status. Anything kept, anonymized or
        not, gets the usual secret-key redaction and size cap.
        """
        gated = self._privacy_gate(args)
        if isinstance(gated, _Elided):
            return json_dumps({_CONTENT_GATED_MARKER: gated.reason})
        return redact_tool_args_json(gated)

    def _privacy_gate_metadata(
        self, metadata: Optional[dict[str, Any]]
    ) -> dict[str, Any]:
        """Gate a content-bearing metadata dict, honouring privacy mode (F076).

        Same policy as :meth:`_privacy_gate_args_json` but returns a dict for
        the ``metadata`` JSON columns. Operational keys the caller injects for
        forensics (e.g. ``metric_name``) are added by the caller *after* this
        gate, so they are never elided. The result is always a new dict, so
        stamping those keys never changes the dict the caller passed in.
        """
        gated = self._privacy_gate(metadata or {})
        if isinstance(gated, _Elided):
            return {_CONTENT_GATED_MARKER: gated.reason}
        return dict(gated)

    def _privacy_gate_text(self, text: Optional[str]) -> Optional[str]:
        """Gate a free-form text field (e.g. ``error_message``) by privacy mode.

        Error/response text can echo user or tool input verbatim, so it is
        content-bearing just like args/metadata (F076). An elided text becomes
        the gated marker; the row still records status/latency, so metering and
        the honesty-layer's read of ``result_status`` are unaffected.
        """
        if text is None:
            return None
        gated = self._privacy_gate(text)
        if isinstance(gated, _Elided):
            return _CONTENT_GATED_MARKER
        return gated

    async def initialize(self) -> None:
        """Create tables if not exists."""
        ts_type = self.timestamp_type()
        ts_default = self.now_default()
        json_type = self.json_type()
        bool_type = self.boolean_type()
        int_pk_type = self.integer_primary_key_type()
        float_type = self.float_type()

        # Original observability table for tool calls, metrics, etc.
        await self._backend.execute_script(f"""
            CREATE TABLE IF NOT EXISTS a2a_observability (
                id TEXT PRIMARY KEY,
                timestamp {ts_type} {ts_default},
                agent_name TEXT NOT NULL,
                session_id TEXT,
                event_type TEXT NOT NULL,
                tool_name TEXT,
                duration_ms INTEGER,
                success {bool_type} DEFAULT {self.to_bool_param(True)},
                error_message TEXT,
                metadata {json_type} DEFAULT '{{}}'
            )
        """)

        await self._backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_obs_agent_type ON a2a_observability(agent_name, event_type)"
        )
        await self._backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_obs_timestamp ON a2a_observability(timestamp)"
        )
        await self._backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_obs_session ON a2a_observability(session_id)"
        )

        # New LLM calls table for detailed LLM observability
        await self._backend.execute_script(f"""
            CREATE TABLE IF NOT EXISTS a2a_llm_calls (
                id TEXT PRIMARY KEY,
                timestamp {ts_type} {ts_default},
                agent_did TEXT,
                session_id TEXT,
                companion_id TEXT,
                user_id TEXT,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                system_prompt_preview TEXT,
                user_prompt_preview TEXT,
                response_preview TEXT,
                input_tokens INTEGER,
                output_tokens INTEGER,
                duration_ms INTEGER NOT NULL,
                success {bool_type} DEFAULT {self.to_bool_param(True)},
                error_message TEXT,
                tool_calls {json_type},
                metadata {json_type} DEFAULT '{{}}',
                cost_usd {float_type},
                cost_basis TEXT,
                cost_reason TEXT,
                cost_computed_usd {float_type}
            )
        """)

        await self._backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_llm_calls_timestamp ON a2a_llm_calls(timestamp)"
        )
        await self.add_column_if_missing("a2a_llm_calls", "agent_did", "TEXT")
        # #4614: the call's canonical cost (``kestrel_sovereign.llm.call_cost``).
        # Rows written before these columns keep NULL and read back unpriced.
        await self.add_column_if_missing("a2a_llm_calls", "cost_usd", float_type)
        await self.add_column_if_missing("a2a_llm_calls", "cost_basis", "TEXT")
        await self.add_column_if_missing("a2a_llm_calls", "cost_reason", "TEXT")
        await self.add_column_if_missing(
            "a2a_llm_calls", "cost_computed_usd", float_type
        )
        await self._backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_llm_calls_agent ON a2a_llm_calls(agent_did)"
        )
        await self._backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_llm_calls_session ON a2a_llm_calls(session_id)"
        )
        await self._backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_llm_calls_companion ON a2a_llm_calls(companion_id)"
        )
        await self._backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_llm_calls_model ON a2a_llm_calls(model)"
        )
        await self._backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_llm_calls_provider ON a2a_llm_calls(provider)"
        )

        await self._backend.execute_script(f"""
            CREATE TABLE IF NOT EXISTS a2a_tool_dispatches (
                id {int_pk_type},
                agent_did TEXT NOT NULL,
                session_id TEXT,
                turn_id TEXT NOT NULL,
                ts {ts_type} {ts_default},
                tool_name TEXT NOT NULL,
                adapter TEXT NOT NULL,
                args_redacted {json_type} NOT NULL,
                result_status TEXT NOT NULL CHECK (
                    result_status IN ('success', 'error', 'empty', 'policy_denied', 'timeout')
                ),
                error_class TEXT,
                error_message TEXT,
                latency_ms INTEGER NOT NULL,
                result_size_bytes INTEGER,
                dispatch_id TEXT,
                parent_dispatch_id TEXT,
                native_action {json_type}
            )
        """)
        await self.add_column_if_missing("a2a_tool_dispatches", "dispatch_id", "TEXT")
        await self.add_column_if_missing(
            "a2a_tool_dispatches", "parent_dispatch_id", "TEXT"
        )
        await self.add_column_if_missing('a2a_tool_dispatches', 'native_action', json_type)
        await self._backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_tool_dispatches_agent_turn "
            "ON a2a_tool_dispatches(agent_did, turn_id, id)"
        )
        await self._backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_tool_dispatches_dispatch "
            "ON a2a_tool_dispatches(agent_did, dispatch_id)"
        )
        await self._backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_tool_dispatches_parent "
            "ON a2a_tool_dispatches(agent_did, parent_dispatch_id)"
        )
        await self._backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_tool_dispatches_agent_ts "
            "ON a2a_tool_dispatches(agent_did, ts)"
        )
        await self._backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_tool_dispatches_status "
            "ON a2a_tool_dispatches(agent_did, result_status)"
        )

        logger.info(f"ObservabilityStore initialized ({self._backend.backend_type})")

    async def log_tool_dispatch(
        self, entry: ToolDispatchEntry, *, required: bool = False,
    ) -> None:
        """Write the canonical dispatch row; required callers observe failures."""
        private = private_capability_tool_name(entry.tool_name)
        try:
            native_action = None
            if entry.native_action is not None:
                from kestrel_sdk.tools import NativeActionContext
                # This fixed identity shape is already bounded by the SDK.
                # Argument redaction/preview limits must not alter its labels.
                native_action = NativeActionContext(**entry.native_action).to_dict()
            await self._backend.execute(
                """
                INSERT INTO a2a_tool_dispatches (
                    agent_did, session_id, turn_id, ts, tool_name, adapter,
                    args_redacted, result_status, error_class, error_message,
                    latency_ms, result_size_bytes, dispatch_id,
                    parent_dispatch_id, native_action
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.agent_did,
                    entry.session_id,
                    entry.turn_id,
                    self.now_utc_param(),
                    entry.tool_name,
                    entry.adapter,
                    self._privacy_gate_args_json(
                        {"_private_capability": True} if private else entry.args_redacted
                    ),
                    entry.result_status,
                    entry.error_class,
                    _cap_text(
                        self._privacy_gate_text(None if private else entry.error_message),
                        MAX_TOOL_ERROR_MESSAGE_CHARS,
                    ),
                    int(entry.latency_ms),
                    entry.result_size_bytes,
                    entry.dispatch_id or generate_id(),
                    entry.parent_dispatch_id,
                    json_dumps(self._privacy_gate_metadata(
                        {'_private_capability': True} if private else native_action))
                    if native_action is not None else None,
                ),
            )
        except Exception as exc:
            self._dispatch_audit_failures += 1
            self._dispatch_audit_last_failure_at = datetime.now(timezone.utc)
            self._dispatch_audit_last_error = exception_log_summary(exc)
            if required:
                raise
            logger.warning(
                "a2a_tool_dispatches write failed for %s: %s",
                entry.tool_name, self._dispatch_audit_last_error,
            )
        else:
            # A write inside the caller's transaction is not a landed row until
            # that transaction commits; a rollback must not report one (#4002).
            call_after_backend_commit(self._backend, self._record_dispatch_audit_landed)

    def _record_dispatch_audit_landed(self) -> None:
        self._dispatch_audit_last_success_at = datetime.now(timezone.utc)

    async def log_structured_tool_call(self, entry: ToolDispatchEntry) -> None:
        """Compatibility alias for callers/tests using the original #1239 name."""
        await self.log_tool_dispatch(entry)

    async def tool_failure_rate(
        self, agent_did: str, last_n_turns: int = 100
    ) -> dict[str, Any]:
        """Return per-tool/per-error counts and rates for recent turns."""
        turn_rows = await self._backend.fetch_all(
            """
            SELECT turn_id
            FROM (
                SELECT turn_id, MAX(id) AS last_id
                FROM a2a_tool_dispatches
                WHERE agent_did = ? AND turn_id IS NOT NULL
                GROUP BY turn_id
                ORDER BY last_id DESC
                LIMIT ?
            )
            """,
            (agent_did, int(last_n_turns)),
        )
        turn_ids = [row[0] for row in turn_rows]
        if not turn_ids:
            return {
                "agent_did": agent_did,
                "last_n_turns": int(last_n_turns),
                "turns_observed": 0,
                "total_calls": 0,
                "failure_calls": 0,
                "failure_rate": 0.0,
                "dominant_failures": [],
            }

        placeholders = ", ".join("?" for _ in turn_ids)
        params = (agent_did, *turn_ids)
        total_row = await self._backend.fetch_one(
            f"""
            SELECT COUNT(*)
            FROM a2a_tool_dispatches
            WHERE agent_did = ? AND turn_id IN ({placeholders})
            """,
            params,
        )
        failures = await self._backend.fetch_all(
            f"""
            SELECT
                tool_name,
                COALESCE(error_class, result_status) AS error_class,
                COUNT(*) AS count
            FROM a2a_tool_dispatches
            WHERE agent_did = ?
              AND turn_id IN ({placeholders})
              AND result_status != 'success'
            GROUP BY tool_name, COALESCE(error_class, result_status)
            ORDER BY count DESC, tool_name ASC, error_class ASC
            """,
            params,
        )
        failure_total = sum(int(row[2]) for row in failures)
        total_calls = int(total_row[0] if total_row else 0)
        return {
            "agent_did": agent_did,
            "last_n_turns": int(last_n_turns),
            "turns_observed": len(turn_ids),
            "total_calls": total_calls,
            "failure_calls": failure_total,
            "failure_rate": failure_total / total_calls if total_calls else 0.0,
            "dominant_failures": [
                {
                    "tool_name": row[0],
                    "error_class": row[1],
                    "count": int(row[2]),
                    "rate": int(row[2]) / total_calls if total_calls else 0.0,
                }
                for row in failures
            ],
        }

    async def recent_failures(
        self, agent_did: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        rows = await self._backend.fetch_all(
            """
            SELECT
                id, agent_did, session_id, turn_id, ts, tool_name, adapter,
                args_redacted, result_status, error_class, error_message,
                latency_ms, result_size_bytes, dispatch_id, parent_dispatch_id, native_action
            FROM a2a_tool_dispatches
            WHERE agent_did = ? AND result_status != 'success'
            ORDER BY id DESC
            LIMIT ?
            """,
            (agent_did, int(limit)),
        )
        return [
            {
                "id": row[0],
                "agent_did": row[1],
                "session_id": row[2],
                "turn_id": row[3],
                "ts": str(row[4]) if row[4] is not None else None,
                "tool_name": row[5],
                "adapter": row[6],
                "args_redacted": json_loads(row[7]) if row[7] else {},
                "result_status": row[8],
                "error_class": row[9],
                "error_message": row[10],
                "latency_ms": row[11],
                "result_size_bytes": row[12],
                "dispatch_id": row[13],
                "parent_dispatch_id": row[14],
                'native_action': json_loads(row[15]) if row[15] else None,
            }
            for row in rows
        ]

    async def purge_observability_since(
        self,
        since_iso: str,
        *,
        agent_did: Optional[str] = None,
        agent_name: Optional[str] = None,
    ) -> dict[str, int]:
        """Safety-net sweep for the EPHEMERAL leak-purge (F076).

        Deletes ``a2a_tool_dispatches`` and ``a2a_observability`` rows authored
        on/after ``since_iso`` — the watermark recorded when the agent entered
        EPHEMERAL. This is the inverse of the privacy gate above: the gate stops
        content-bearing payloads from landing during the stint; this sweep
        scrubs any that slipped through (or predated the gate being wired up).

        The watermark from ``PrivacyEnforcingStorage`` uses SQLite's
        ``datetime('now')`` shape (space separator, no offset), but the store
        writes ISO-8601 timestamps (``T`` separator, offset). A raw
        lexicographic ``>=`` between the two would mis-order at the separator
        (space ``0x20`` vs ``T`` ``0x54``) and over-delete — the same class of
        bug #867 documents. So we normalize the watermark to the store's own
        timestamp form before comparing.

        Scoped by ``agent_did`` (tool dispatches) / ``agent_name``
        (observability) when provided so a shared PostgreSQL backend never
        reaches across tenants.

        Every independent table sweep is attempted even if a prior one fails.
        On full success returns ``{table: rows_deleted}``. If any sweep fails,
        raises :class:`ObservabilityPurgeError` carrying the per-table successes
        and failures — a failed sweep is NEVER collapsed into a clean ``0`` (the
        pre-#2673 behaviour that let "could not delete" read as "nothing found").
        """
        since_param = self._normalize_since_param(since_iso)
        counts: dict[str, int] = {}
        failures: dict[str, str] = {}
        original_errors: list[BaseException] = []

        dispatch_where = "ts >= ?"
        dispatch_params: list[Any] = [since_param]
        if agent_did:
            dispatch_where += " AND agent_did = ?"
            dispatch_params.append(agent_did)
        try:
            counts["a2a_tool_dispatches"] = await self._backend.execute(
                f"DELETE FROM a2a_tool_dispatches WHERE {dispatch_where}",
                tuple(dispatch_params),
            )
        except Exception as exc:  # noqa: BLE001 - retained, never collapsed to a clean 0
            logger.warning(
                "purge_observability_since: tool-dispatch sweep failed: %s", exc
            )
            failures["a2a_tool_dispatches"] = repr(exc)
            original_errors.append(exc)

        obs_where = "timestamp >= ?"
        obs_params: list[Any] = [since_param]
        if agent_name:
            obs_where += " AND agent_name = ?"
            obs_params.append(agent_name)
        try:
            counts["a2a_observability"] = await self._backend.execute(
                f"DELETE FROM a2a_observability WHERE {obs_where}",
                tuple(obs_params),
            )
        except Exception as exc:  # noqa: BLE001 - retained, never collapsed to a clean 0
            logger.warning(
                "purge_observability_since: observability sweep failed: %s", exc
            )
            failures["a2a_observability"] = repr(exc)
            original_errors.append(exc)

        if failures:
            # Both sweeps were attempted; surface the failure(s) (with the
            # successful counts riding along) so the EPHEMERAL purge records the
            # failed table as FAILED rather than a clean zero (#2673).
            # Keep the existing table/count diagnostics without reducing
            # native outcome/debt owners to strings. The explicit chain is
            # required by privacy cleanup's fatal-control classification.
            raise ObservabilityPurgeError(
                counts, failures
            ) from execution_terminal_error(*original_errors, retain_originals=True)

        return counts

    def _normalize_since_param(self, since_iso: str) -> Any:
        """Coerce a watermark string into the store's timestamp parameter form.

        Accepts both the ``YYYY-MM-DD HH:MM:SS[.ffffff]`` watermark shape and a
        full ISO-8601 string; returns a value comparable against the rows this
        store writes (``datetime`` for PostgreSQL, ISO string for SQLite).

        Floored to the start of the watermark's second, as it was while the
        watermark carried whole seconds (#3227). A row's ``timestamp`` may be
        an event time a producer supplied after the fact (``log_tool_call``),
        so a row written during the stint can carry a stamp earlier in the
        transition second, and the sweep must not leave it behind.
        """
        raw = str(since_iso).strip()
        try:
            dt = datetime.fromisoformat(raw.replace(" ", "T"))
        except ValueError:
            return since_iso
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return self.to_timestamp_param(dt.replace(microsecond=0))

    async def log_tool_call(
        self,
        agent_name: str,
        tool_name: str,
        session_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        timestamp: Optional[datetime] = None,
    ) -> str:
        """Log start of tool call. Returns event_id for timing.

        ``timestamp`` lets an external producer preserve the original event
        time (e.g. telemetry pushed after the fact); defaults to now.
        """
        event_id = generate_id()
        if private_capability_tool_name(tool_name):
            metadata = {"_private_capability": True}
        now = self.to_timestamp_param(timestamp) if timestamp else self.now_utc_param()

        await self._backend.execute(
            """
            INSERT INTO a2a_observability
            (id, timestamp, agent_name, session_id, event_type, tool_name, metadata)
            VALUES (?, ?, ?, ?, 'tool_call', ?, ?)
            """,
            (
                event_id,
                now,
                agent_name,
                session_id,
                tool_name,
                json_dumps(self._privacy_gate_metadata(metadata)),
            ),
        )

        return event_id

    async def log_tool_response(
        self,
        event_id: str,
        success: bool,
        duration_ms: int,
        error_message: Optional[str] = None,
    ) -> None:
        """Log completion of tool call with timing."""
        if error_message is not None:
            row = await self._backend.fetch_one(
                "SELECT tool_name FROM a2a_observability WHERE id = ?", (event_id,),
            )
            if row is not None and private_capability_tool_name(row[0]):
                error_message = None
        await self._backend.execute(
            """
            UPDATE a2a_observability
            SET success = ?, duration_ms = ?, error_message = ?,
                event_type = 'tool_response'
            WHERE id = ?
            """,
            (
                self.to_bool_param(success),
                duration_ms,
                self._privacy_gate_text(error_message),
                event_id,
            ),
        )

    async def log_agent_response(
        self,
        agent_name: str,
        duration_ms: int,
        success: bool = True,
        session_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        timestamp: Optional[datetime] = None,
    ) -> str:
        """Log an agent response. Returns event_id.

        ``timestamp`` preserves an external producer's original event time;
        defaults to now.
        """
        event_id = generate_id()
        now = self.to_timestamp_param(timestamp) if timestamp else self.now_utc_param()

        await self._backend.execute(
            """
            INSERT INTO a2a_observability
            (id, timestamp, agent_name, session_id, event_type, duration_ms, success, metadata)
            VALUES (?, ?, ?, ?, 'agent_response', ?, ?, ?)
            """,
            (
                event_id,
                now,
                agent_name,
                session_id,
                duration_ms,
                self.to_bool_param(success),
                json_dumps(self._privacy_gate_metadata(metadata)),
            ),
        )

        return event_id

    async def log_error(
        self,
        agent_name: str,
        error_type: str,
        error_message: str,
        session_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        timestamp: Optional[datetime] = None,
    ) -> str:
        """Log an error event. Returns event_id.

        ``timestamp`` preserves an external producer's original event time;
        defaults to now.
        """
        event_id = generate_id()
        # Gate the caller's content-bearing metadata, THEN stamp the
        # operational key so it always survives the gate (F076).
        meta = self._privacy_gate_metadata(metadata)
        meta["error_type"] = error_type
        now = self.to_timestamp_param(timestamp) if timestamp else self.now_utc_param()

        await self._backend.execute(
            """
            INSERT INTO a2a_observability
            (id, timestamp, agent_name, session_id, event_type, success, error_message, metadata)
            VALUES (?, ?, ?, ?, 'error', ?, ?, ?)
            """,
            (
                event_id,
                now,
                agent_name,
                session_id,
                self.to_bool_param(False),
                self._privacy_gate_text(error_message),
                json_dumps(meta),
            ),
        )

        return event_id

    async def log_metric(
        self,
        agent_name: str,
        metric_name: str,
        metric_value: float,
        metadata: Optional[dict[str, Any]] = None,
        session_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> str:
        """Log a metric value. Returns event_id.

        ``timestamp`` preserves an external producer's original event time;
        defaults to now.
        """
        event_id = generate_id()
        # Gate the caller's content-bearing metadata, THEN stamp the
        # operational keys so name/value always survive the gate (F076).
        meta = self._privacy_gate_metadata(metadata)
        meta["metric_name"] = metric_name
        meta["metric_value"] = metric_value
        now = self.to_timestamp_param(timestamp) if timestamp else self.now_utc_param()

        await self._backend.execute(
            """
            INSERT INTO a2a_observability
            (id, timestamp, agent_name, session_id, event_type, metadata)
            VALUES (?, ?, ?, ?, 'metric', ?)
            """,
            (event_id, now, agent_name, session_id, json_dumps(meta)),
        )

        return event_id

    async def query_events(
        self,
        agent_name: Optional[str] = None,
        event_type: Optional[str] = None,
        session_id: Optional[str] = None,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        limit: int = 100,
        metadata_equals: Optional[tuple[str, str]] = None,
    ) -> list[ObservabilityEvent]:
        """Query observability events with filters.

        ``metadata_equals`` is a ``(json_key, value)`` pair that matches a
        top-level string field inside the JSON ``metadata`` column (e.g.
        ``("metric_name", "assistant_turn_persist_failed")``). It pushes the
        filter into SQL so ``limit`` applies to the matching rows rather than
        to every row of the ``event_type``. The predicate uses each backend's
        native JSON accessor — ``metadata ->> ?`` on PostgreSQL (JSONB),
        ``json_extract(metadata, ?)`` on SQLite — so it is an exact, portable
        structural match (not a substring ``LIKE``) on both backends.
        """
        conditions = []
        params: list[Any] = []

        if agent_name:
            conditions.append("agent_name = ?")
            params.append(agent_name)
        if event_type:
            conditions.append("event_type = ?")
            params.append(event_type)
        if session_id:
            conditions.append("session_id = ?")
            params.append(session_id)
        if metadata_equals:
            json_key, json_value = metadata_equals
            if self.is_postgres:
                conditions.append("metadata ->> ? = ?")
                params.append(json_key)
            else:
                conditions.append("json_extract(metadata, ?) = ?")
                params.append(f"$.{json_key}")
            params.append(json_value)
        if since:
            conditions.append("timestamp >= ?")
            params.append(self.to_timestamp_param(since))
        if until:
            conditions.append("timestamp <= ?")
            params.append(self.to_timestamp_param(until))

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        params.append(limit)

        rows = await self._backend.fetch_all(
            f"""
            SELECT * FROM a2a_observability
            {where}
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            tuple(params),
        )
        return [self._row_to_event(row) for row in rows]

    async def get_metric_summary(
        self,
        metric_name: str,
        agent_name: Optional[str] = None,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        limit: int = 5000,
        sample_limit: int = 20,
    ) -> dict[str, Any]:
        """Summarize a single named metric over a window (#969).

        Metrics are stored as ``event_type='metric'`` rows with the metric name
        inside the JSON ``metadata`` (there is no dedicated column). Consistent
        with how this store reads all JSON metadata in Python, we fetch the
        metric events in the window and aggregate by name in Python — portable
        across the SQLite and Postgres backends with no backend-specific JSON
        SQL. Surfaces otherwise-"dark" forensic metrics such as
        ``assistant_turn_persist_failed``.

        Returns ``metric_name``, ``count``, ``total_value``, ``first_seen``,
        ``last_seen``, ``by_agent`` counts, recent ``samples`` (each carrying
        the metric's forensic metadata, e.g. ``error_type``/``session_id``),
        and ``truncated`` (True if the window held more than ``limit`` metric
        events, so ``count`` is a lower bound).
        """
        # Push the metric-name filter into SQL so ``limit`` bounds THIS metric's
        # rows, not all metric events. Without this, a rare forensic metric
        # (e.g. assistant_turn_persist_failed) would be missed entirely when a
        # high-volume metric (feature_tools_built_streaming) fills the newest
        # ``limit`` rows. The parsed-metadata check below stays authoritative (#969).
        events = await self.query_events(
            agent_name=agent_name,
            event_type="metric",
            since=since,
            until=until,
            limit=limit + 1,
            metadata_equals=("metric_name", metric_name),
        )
        truncated = len(events) > limit
        if truncated:
            events = events[:limit]

        matched = [
            e for e in events if (e.metadata or {}).get("metric_name") == metric_name
        ]

        total_value = 0.0
        for e in matched:
            try:
                total_value += float((e.metadata or {}).get("metric_value") or 0)
            except (TypeError, ValueError):
                pass

        by_agent: dict[str, int] = {}
        for e in matched:
            by_agent[e.agent_name] = by_agent.get(e.agent_name, 0) + 1

        timestamps = [e.timestamp for e in matched if e.timestamp is not None]
        # query_events returns newest-first, so ``matched`` is already DESC.
        samples = [
            {
                "timestamp": str(e.timestamp),
                "agent_name": e.agent_name,
                "value": (e.metadata or {}).get("metric_value"),
                "metadata": {
                    k: v
                    for k, v in (e.metadata or {}).items()
                    if k not in ("metric_name", "metric_value")
                },
            }
            for e in matched[:sample_limit]
        ]

        return {
            "metric_name": metric_name,
            "count": len(matched),
            "total_value": total_value,
            "first_seen": str(min(timestamps)) if timestamps else None,
            "last_seen": str(max(timestamps)) if timestamps else None,
            "by_agent": by_agent,
            "samples": samples,
            "truncated": truncated,
        }

    async def get_event(self, event_id: str) -> Optional[ObservabilityEvent]:
        """Get a specific event by ID."""
        row = await self._backend.fetch_one(
            "SELECT * FROM a2a_observability WHERE id = ?",
            (event_id,),
        )
        if not row:
            return None
        return self._row_to_event(row)

    async def prune_old_events(self, older_than_days: int = 30) -> int:
        """Delete old events. Returns count deleted."""
        from datetime import datetime, timedelta, timezone

        cutoff = datetime.now(timezone.utc) - timedelta(days=int(older_than_days))
        cutoff_str = cutoff.strftime("%Y-%m-%dT%H:%M:%S")
        rows_affected = await self._backend.execute(
            "DELETE FROM a2a_observability WHERE timestamp < ?",
            (cutoff_str,),
        )
        return rows_affected

    def _row_to_event(self, row: tuple) -> ObservabilityEvent:
        """
        Convert database row to ObservabilityEvent object.

        Row columns (in order):
        0: id, 1: timestamp, 2: agent_name, 3: session_id, 4: event_type,
        5: tool_name, 6: duration_ms, 7: success, 8: error_message, 9: metadata
        """
        return ObservabilityEvent(
            event_id=row[0],
            timestamp=self.from_timestamp_field(row[1]),
            agent_name=row[2],
            session_id=row[3],
            event_type=row[4],
            tool_name=row[5],
            duration_ms=row[6],
            success=self.from_bool_field(row[7]),
            error_message=row[8],
            metadata=json_loads(row[9]) if row[9] else {},
        )

    # ==========================================================================
    # LLM Call Observability (A2A-compatible)
    # ==========================================================================

    async def log_llm_call(
        self,
        provider: str,
        model: str,
        duration_ms: int,
        success: bool = True,
        session_id: Optional[str] = None,
        companion_id: Optional[str] = None,
        user_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        user_prompt: Optional[str] = None,
        response: Optional[str] = None,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        error_message: Optional[str] = None,
        tool_calls: Optional[list[dict]] = None,
        metadata: Optional[dict[str, Any]] = None,
        agent_did: Optional[str] = None,
        cost: Optional[CallCost] = None,
    ) -> str:
        """
        Log an LLM call with full details for observability.

        This is the key method for debugging model selection issues.
        Every LLM call should be logged here.

        Args:
            provider: Provider name (e.g., "openai", "ollama", "xai")
            model: Model name (e.g., "gpt-5.1", "llama3.2")
            duration_ms: Call duration in milliseconds
            success: Whether the call succeeded
            session_id: Optional A2A session ID
            companion_id: Optional companion UUID
            user_id: Optional user UUID
            system_prompt: Full system prompt (stored as preview)
            user_prompt: Full user prompt (stored as preview)
            response: Full response (stored as preview)
            input_tokens: Token count for input
            output_tokens: Token count for output
            error_message: Error message if failed
            tool_calls: List of tool calls if any
            metadata: Additional metadata dict
            agent_did: Agent DID that owns the LLM call
            cost: The call's canonical cost (#4614). Content-free, so it is
                stored outside the privacy gate, like the token counts.
                ``None`` stores no cost; the row then reads back unpriced.

        Returns:
            event_id for the logged call
        """
        event_id = generate_id()
        now = self.now_utc_param()

        # Privacy-gate content-bearing fields FIRST (F076): prompts/response
        # previews, error text, tool-call args, and metadata all echo user
        # content, so they must honour the agent's privacy mode exactly like
        # the tool-call sink does. EPHEMERAL/ISOLATED elide to the gated
        # marker, ANONYMOUS anonymizes; counts/latency/model always persist.
        system_prompt = self._privacy_gate_text(system_prompt)
        user_prompt = self._privacy_gate_text(user_prompt)
        response = self._privacy_gate_text(response)
        error_message = self._privacy_gate_text(error_message)
        # The private inference lease that served the call (#3912) is an
        # opaque generated identifier, not content: health attributes the
        # lease route's rows by it, so it is stamped after the gate, like
        # ``metric_name``. Nothing else is carried past the gate.
        lease_id = (
            metadata.get("inference_lease_id") if isinstance(metadata, dict) else None
        )
        metadata = self._privacy_gate_metadata(metadata)
        if isinstance(lease_id, str) and lease_id:
            metadata["inference_lease_id"] = lease_id
        tool_calls_json = (
            self._privacy_gate_args_json(redact_private_capability_tool_calls(tool_calls))
            if tool_calls else None
        )

        # Truncate prompts/response to preview (first 500 chars)
        preview_len = 500
        system_preview = system_prompt[:preview_len] if system_prompt else None
        user_preview = user_prompt[:preview_len] if user_prompt else None
        response_preview = response[:preview_len] if response else None

        await self._backend.execute(
            """
            INSERT INTO a2a_llm_calls
            (id, timestamp, agent_did, session_id, companion_id, user_id, provider, model,
             system_prompt_preview, user_prompt_preview, response_preview,
             input_tokens, output_tokens, duration_ms, success, error_message,
             tool_calls, metadata,
             cost_usd, cost_basis, cost_reason, cost_computed_usd)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                now,
                agent_did,
                session_id,
                companion_id,
                user_id,
                provider,
                model,
                system_preview,
                user_preview,
                response_preview,
                input_tokens,
                output_tokens,
                duration_ms,
                self.to_bool_param(success),
                error_message,
                tool_calls_json,
                json_dumps(metadata or {}),
                cost.amount_usd if cost else None,
                cost.basis.value if cost else None,
                cost.reason if cost else None,
                cost.computed_usd if cost else None,
            ),
        )

        logger.debug(
            f"Logged LLM call: {provider}/{model} "
            f"(duration: {duration_ms}ms, success: {success})"
        )
        return event_id

    async def query_llm_calls(
        self,
        agent_did: Optional[str] = None,
        session_id: Optional[str] = None,
        companion_id: Optional[str] = None,
        user_id: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        success: Optional[bool] = None,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        limit: int = 100,
    ) -> list[LLMCallEvent]:
        """
        Query LLM call events with filters.

        Args:
            agent_did: Filter by agent DID
            session_id: Filter by session
            companion_id: Filter by companion
            user_id: Filter by user
            provider: Filter by provider
            model: Filter by model
            success: Filter by success status
            since: Start timestamp
            until: End timestamp
            limit: Max results to return

        Returns:
            List of LLMCallEvent objects
        """
        conditions = []
        params: list[Any] = []

        if session_id:
            conditions.append("session_id = ?")
            params.append(session_id)
        if agent_did:
            conditions.append("agent_did = ?")
            params.append(agent_did)
        if companion_id:
            conditions.append("companion_id = ?")
            params.append(companion_id)
        if user_id:
            conditions.append("user_id = ?")
            params.append(user_id)
        if provider:
            conditions.append("provider = ?")
            params.append(provider)
        if model:
            conditions.append("model = ?")
            params.append(model)
        if success is not None:
            conditions.append("success = ?")
            params.append(self.to_bool_param(success))
        if since:
            conditions.append("timestamp >= ?")
            params.append(self.to_timestamp_param(since))
        if until:
            conditions.append("timestamp <= ?")
            params.append(self.to_timestamp_param(until))

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        params.append(limit)

        rows = await self._backend.fetch_all(
            f"""
            SELECT
                id, timestamp, agent_did, session_id, companion_id, user_id,
                provider, model, system_prompt_preview, user_prompt_preview,
                response_preview, input_tokens, output_tokens, duration_ms,
                success, error_message, tool_calls, metadata,
                cost_usd, cost_basis, cost_reason, cost_computed_usd
            FROM a2a_llm_calls
            {where}
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            tuple(params),
        )
        return [self._row_to_llm_call(row) for row in rows]

    async def get_llm_stats(
        self,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        agent_did: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Get aggregated LLM usage statistics.

        ``agent_did`` limits every figure to that agent's calls; ``None``
        reads every row the table holds.

        Returns:
            Dictionary with stats:
            - total_calls
            - success_rate
            - avg_duration_ms
            - total_input_tokens
            - total_output_tokens
            - calls_by_provider
            - calls_by_model
            - cost_by_agent_model_route: see :meth:`_cost_breakdown`
            - cost_totals: the breakdown summed over its rows
        """
        conditions = []
        params: list[Any] = []

        if agent_did:
            conditions.append("agent_did = ?")
            params.append(agent_did)
        if since:
            conditions.append("timestamp >= ?")
            params.append(self.to_timestamp_param(since))
        if until:
            conditions.append("timestamp <= ?")
            params.append(self.to_timestamp_param(until))

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        # Get overall stats
        row = await self._backend.fetch_one(
            f"""
            SELECT
                COUNT(*) as total_calls,
                AVG(duration_ms) as avg_duration_ms,
                SUM(CASE WHEN success = {self.to_bool_param(True)} THEN 1 ELSE 0 END) as success_count,
                SUM(input_tokens) as total_input_tokens,
                SUM(output_tokens) as total_output_tokens
            FROM a2a_llm_calls
            {where}
            """,
            tuple(params),
        )

        total_calls = row[0] if row else 0
        success_count = row[2] if row else 0
        success_rate = (success_count / total_calls * 100) if total_calls > 0 else 0

        # Get calls by provider
        provider_rows = await self._backend.fetch_all(
            f"""
            SELECT provider, COUNT(*) as count
            FROM a2a_llm_calls
            {where}
            GROUP BY provider
            ORDER BY count DESC
            """,
            tuple(params),
        )
        calls_by_provider = {r[0]: r[1] for r in provider_rows}

        # Get calls by model
        model_rows = await self._backend.fetch_all(
            f"""
            SELECT model, COUNT(*) as count
            FROM a2a_llm_calls
            {where}
            GROUP BY model
            ORDER BY count DESC
            """,
            tuple(params),
        )
        calls_by_model = {r[0]: r[1] for r in model_rows}

        cost_rows = await self._cost_breakdown(where, params)

        return {
            "total_calls": total_calls,
            "success_rate": round(success_rate, 2),
            "avg_duration_ms": round(row[1], 2) if row and row[1] else 0,
            "total_input_tokens": row[3] if row else 0,
            "total_output_tokens": row[4] if row else 0,
            "calls_by_provider": calls_by_provider,
            "calls_by_model": calls_by_model,
            "cost_by_agent_model_route": cost_rows,
            "cost_totals": _cost_totals(cost_rows),
        }

    async def _cost_breakdown(
        self, where: str, params: list[Any]
    ) -> list[dict[str, Any]]:
        """What each model cost, per agent and route, over the filtered calls.

        Sums the canonical per-call cost each row stores (#4614); it computes
        no cost itself. One entry per ``(agent_did, route, model)``:

        - ``spend_usd``: money spent, the ``provider_reported`` and
          ``computed`` amounts summed. ``None`` when no call was priced,
          never ``0``.
        - ``by_basis``: per basis present, its call count and figures.
          ``subscription`` carries ``estimate_usd``, an API-equivalent
          estimate that is never spend; ``unpriced`` carries its reasons;
          ``provider_reported`` carries the canonical pricing's
          ``computed_usd`` and the number of ``disagreeing_calls``.
        """
        rows = await self._backend.fetch_all(
            f"""
            SELECT
                agent_did, provider, model, cost_basis, cost_reason,
                CASE WHEN cost_usd IS NULL THEN 0
                     WHEN cost_usd >= 0 THEN 1
                     ELSE 2 END,
                COUNT(*),
                SUM(input_tokens),
                SUM(output_tokens),
                SUM(cost_usd),
                SUM(cost_computed_usd),
                COUNT(cost_computed_usd),
                SUM(CASE WHEN cost_usd IS NOT NULL
                          AND cost_computed_usd IS NOT NULL
                          AND ABS(cost_usd - cost_computed_usd) >= ?
                    THEN 1 ELSE 0 END)
            FROM a2a_llm_calls
            {where}
            GROUP BY agent_did, provider, model, cost_basis, cost_reason,
                CASE WHEN cost_usd IS NULL THEN 0
                     WHEN cost_usd >= 0 THEN 1
                     ELSE 2 END
            """,
            (COST_DISAGREEMENT_USD, *params),
        )

        entries: dict[tuple[Any, str, str], dict[str, Any]] = {}
        for (
            agent, route, model, raw_basis, raw_reason, amount_state, calls,
            input_tokens, output_tokens, amount, computed, computed_calls,
            disagreeing,
        ) in rows:
            # The group's rows share basis, reason and whether their amount
            # is absent (0), readable (1) or not (2), so one read decides
            # them all, by the same rule that reads a single call back.
            read = CallCost.from_record(
                amount_usd=None if int(amount_state) == 0 else amount,
                basis=raw_basis,
                reason=raw_reason,
                computed_usd=None,
            )
            basis, reason = read.basis, read.reason
            entry = entries.setdefault(
                (agent, route, model),
                {
                    "agent_did": agent,
                    "route": route,
                    "model": model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "spend_usd": None,
                    "priced_calls": 0,
                    "by_basis": {},
                },
            )
            calls = int(calls or 0)
            entry["calls"] += calls
            entry["input_tokens"] += int(input_tokens or 0)
            entry["output_tokens"] += int(output_tokens or 0)
            slot = entry["by_basis"].setdefault(basis.value, {"calls": 0})
            slot["calls"] += calls

            if basis in SPEND_BASES:
                spent = float(read.amount_usd)
                entry["spend_usd"] = (entry["spend_usd"] or 0.0) + spent
                entry["priced_calls"] += calls
                slot["amount_usd"] = slot.get("amount_usd", 0.0) + spent
            if basis is CostBasis.PROVIDER_REPORTED:
                slot["computed_calls"] = slot.get("computed_calls", 0) + int(
                    computed_calls or 0
                )
                if computed is not None:
                    slot["computed_usd"] = slot.get("computed_usd", 0.0) + float(
                        computed
                    )
                slot["disagreeing_calls"] = slot.get("disagreeing_calls", 0) + int(
                    disagreeing or 0
                )
            elif basis is CostBasis.SUBSCRIPTION:
                slot["estimate_calls"] = slot.get("estimate_calls", 0) + int(
                    computed_calls or 0
                )
                if computed is not None:
                    slot["estimate_usd"] = slot.get("estimate_usd", 0.0) + float(
                        computed
                    )
            elif basis is CostBasis.UNPRICED:
                reasons = slot.setdefault("reasons", {})
                reasons[reason] = reasons.get(reason, 0) + calls

        return sorted(
            entries.values(),
            key=lambda e: (
                -(e["spend_usd"] or 0.0),
                -e["calls"],
                e["agent_did"] or "",
                e["route"],
                e["model"],
            ),
        )

    def _row_to_llm_call(self, row: tuple) -> LLMCallEvent:
        """
        Convert database row to LLMCallEvent object.

        Row columns (in order):
        0: id, 1: timestamp, 2: agent_did, 3: session_id, 4: companion_id,
        5: user_id, 6: provider, 7: model, 8: system_prompt_preview,
        9: user_prompt_preview, 10: response_preview, 11: input_tokens,
        12: output_tokens, 13: duration_ms, 14: success, 15: error_message,
        16: tool_calls, 17: metadata, 18: cost_usd, 19: cost_basis,
        20: cost_reason, 21: cost_computed_usd
        """
        return LLMCallEvent(
            event_id=row[0],
            timestamp=self.from_timestamp_field(row[1]),
            agent_did=row[2],
            session_id=row[3],
            companion_id=row[4],
            user_id=row[5],
            provider=row[6],
            model=row[7],
            system_prompt_preview=row[8],
            user_prompt_preview=row[9],
            response_preview=row[10],
            input_tokens=row[11],
            output_tokens=row[12],
            duration_ms=row[13],
            success=self.from_bool_field(row[14]),
            error_message=row[15],
            tool_calls=_tool_calls_from_column(row[16]),
            metadata=json_loads(row[17]) if row[17] else {},
            cost=CallCost.from_record(
                amount_usd=row[18],
                basis=row[19],
                reason=row[20],
                computed_usd=row[21],
            ).to_dict(),
        )


def _cost_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The cost breakdown summed: spend stays ``None`` until a call is priced."""
    totals: dict[str, Any] = {
        "calls": 0,
        "spend_usd": None,
        "priced_calls": 0,
        "subscription_calls": 0,
        "unpriced_calls": 0,
    }
    for row in rows:
        totals["calls"] += row["calls"]
        totals["priced_calls"] += row["priced_calls"]
        if row["spend_usd"] is not None:
            totals["spend_usd"] = (totals["spend_usd"] or 0.0) + row["spend_usd"]
        by_basis = row["by_basis"]
        totals["subscription_calls"] += by_basis.get(
            CostBasis.SUBSCRIPTION.value, {}
        ).get("calls", 0)
        totals["unpriced_calls"] += by_basis.get(
            CostBasis.UNPRICED.value, {}
        ).get("calls", 0)
    return totals


def _tool_calls_from_column(raw: Any) -> Optional[list[dict]]:
    """Read ``a2a_llm_calls.tool_calls`` back as the list ``LLMCallEvent`` holds.

    The writer stores the call list itself unless it cannot: a payload the
    privacy gate elided is ``{_CONTENT_GATED_MARKER: <reason>}`` (F076, #3920)
    and an oversized one is ``{"_truncated": True, "preview": ...}``. Such a
    marker reads back as the list's only entry, so the row stays readable and
    still says why its calls are missing.
    """
    if not raw:
        return None
    value = json_loads(raw)
    if isinstance(value, dict):
        return [value]
    return value


def redact_tool_args_json(value: Any) -> str:
    """Redact secret-looking fields and cap serialized JSON at ~2 KiB."""
    redacted = _redact(value)
    text = json_dumps(redacted)
    encoded = text.encode("utf-8")
    if len(encoded) <= MAX_TOOL_ARGS_JSON_BYTES:
        return text
    budget = MAX_TOOL_ARGS_JSON_BYTES - 128
    preview = encoded[: max(0, budget)].decode("utf-8", errors="ignore")
    return json_dumps({"_truncated": True, "preview": preview})


def _anonymize_deep(value: Any, anonymize: Callable[[str], str], depth: int = 0) -> Any:
    """Apply PII anonymization to every string leaf of a nested structure (F076).

    Structure (dict/list nesting) is preserved so downstream redaction and size
    capping still see a normal payload; only the human-readable string content
    is scrubbed. Secret-key redaction runs afterwards in ``redact_tool_args_json``.

    It fails closed (#3920): an anonymizer error propagates to the privacy
    gate, which elides the whole field; anything nested past the depth cap
    becomes :data:`_CONTENT_GATED_MARKER`; and no leaf reaches storage without
    passing through the anonymizer. Dict keys are not anonymized.
    """
    if depth > 8:
        return _CONTENT_GATED_MARKER
    if isinstance(value, dict):
        return {
            str(k): _anonymize_deep(v, anonymize, depth + 1) for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_anonymize_deep(item, anonymize, depth + 1) for item in value]
    if isinstance(value, str):
        return anonymize(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return f"<bytes:{len(value)}>"
    # Any other leaf is persisted as its ``str()`` (``json_dumps(default=str)``),
    # so that text is anonymized too.
    return anonymize(str(value))


def infer_tool_result_status(result: Any, status_hint: Optional[str] = None) -> str:
    if status_hint:
        return status_hint
    if result is None or result == "" or result == [] or result == {}:
        return "empty"
    if isinstance(result, dict):
        success = result.get("success")
        status = str(result.get("status", "")).lower()
        error_text = str(result.get("error", ""))
        if error_text.lower().startswith("permission denied"):
            return "policy_denied"
        if (
            success is False
            or status in {"error", "failed", "failure"}
            or result.get("error")
        ):
            return "error"
    # ``failed`` is a flag on some result objects. On a ``ToolResult`` it is
    # the ``failed`` constructor, which would read every result as an error.
    failed = getattr(result, "failed", False)
    if failed and not callable(failed):
        return "error"
    error = getattr(result, "error", None)
    if error:
        return "error"
    status = str(getattr(result, "status", "")).lower()
    if status in {"error", "failed", "failure"}:
        return "error"
    return "success"


def tool_result_size_bytes(result: Any) -> Optional[int]:
    try:
        from kestrel_sovereign.features.base import _serialize_tool_result

        return len(json_dumps(_serialize_tool_result(result)).encode("utf-8"))
    except Exception:
        try:
            return len(str(result).encode("utf-8"))
        except Exception:
            return None


def _redact(value: Any, depth: int = 0) -> Any:
    if depth > 8:
        return "<max-depth>"
    if isinstance(value, dict):
        out = {}
        for key, val in value.items():
            key_str = str(key)
            if _is_secret_key(key_str):
                out[key_str] = "<redacted>"
            else:
                out[key_str] = _redact(val, depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        if len(value) > 50:
            return [_redact(item, depth + 1) for item in value[:50]] + ["<truncated>"]
        return [_redact(item, depth + 1) for item in value]
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, str) and len(value) > 512:
        return value[:512] + "...<truncated>"
    return value


def _is_secret_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    return any(secret in normalized for secret in _SECRET_KEYS)


def _cap_text(value: Optional[str], limit: int) -> Optional[str]:
    if value is None:
        return None
    text = str(value)
    return text if len(text) <= limit else text[:limit]
