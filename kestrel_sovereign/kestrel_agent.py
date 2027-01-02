import asyncio
import contextlib
import hashlib
import inspect
import json
import logging
import math
import os
import sys
import time
import weakref
from dataclasses import dataclass
from dataclasses import replace as _replace_dataclass
from functools import partial
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional
from uuid import uuid4

from kestrel_sovereign.agent.model_preference import resolve_replayed_model_preference
from kestrel_sovereign.llm.provider_policy import (
    OverrideProvenance,
    agent_provenance,
    caller_call_override_scope,
    override_writer,
    system_provenance,
)
from kestrel_sovereign.agent.privacy_state import (
    PRIVACY_STATE_UNRECORDED_MESSAGE,
    PrivacyState,
    RestoredPrivacyState,
    SavedModelPreference,
    resolve_recorded_privacy_state,
    restore_privacy_state,
    transition_origin,
    write_privacy_state,
)
from kestrel_sovereign.audit_time import utc_now_iso
from kestrel_sovereign.config import (
    SEMANTIC_CAPABILITIES_CONFIG_ENV,
    SEMANTIC_CAPABILITIES_CONFIGURED_ENV,
    SEMANTIC_INFERENCE_CONFIG_ENV,
    SEMANTIC_MAINTENANCE_CONFIG_ENV,
    SEMANTIC_MAINTENANCE_CONFIGURED_ENV,
    TRUSTED_AGENTS_DIR,
)
from kestrel_sovereign.features import (
    MandatoryFeatureReadinessError,
    discover_features,
    verify_mandatory_feature_set,
)
from kestrel_sovereign.features.base import Feature, is_isolated_proxy_feature
from kestrel_sovereign.features.config_validation import validate_feature_config
from kestrel_sovereign.features.privacy import PrivacyAgent
from kestrel_sovereign.kestrel_config.constants import SHUTDOWN_TIMEOUT
from kestrel_sovereign.llm.adapter import LLMResponse
from kestrel_sovereign.llm.invocation_context import (
    LLMInvocationContext,
    turn_invocation_scope,
)
from kestrel_sovereign.llm.service import LLMService
from kestrel_sovereign.privacy import PrivacyMode, privacy_mode_to_config
from kestrel_sovereign.prompt_templates import (
    PROMPTS_DIR,
    load_prompt_file as _load_prompt_file,
    user_prompt_template,
)
from kestrel_sovereign.security.assertion_tenant_resolver import (
    _resolve_authenticated_agent_assertion_capability,
)
from kestrel_sovereign.security.encryption import DecryptionError
from kestrel_sovereign.storage import AsyncStorage, PrivacyEnforcingStorage
from kestrel_sovereign.storage.privacy_wrapper import (
    PRIVACY_TRANSITION_RETRY_MESSAGE,
    DurablePersistenceGate,
    DurablePersistenceGateSharedLock,
    EphemeralPurgeReport,
    PrivacyViolationError,
    PurgeOutcome,
    ReentrantTransitionLock,
    StorePurgeResult,
)


class HostFeatureConfigError(RuntimeError):
    """The host could not read the feature configuration it was asked to apply."""


class ColdStartRestoreError(RuntimeError):
    """An agent with no local database has a remote snapshot, or may have
    one, that no configured tier could deliver. Booting would start the agent
    empty, and its next backup would upload that empty database as the latest
    snapshot (#4368)."""


#: Seconds to wait before each retry of one tier's cold-start restore; a tier
#: gets ``len() + 1`` attempts.
COLD_START_RETRY_DELAYS_SECONDS: tuple[float, ...] = (5.0, 30.0)


async def _cold_start_restore(agent: Any, sleep=asyncio.sleep) -> None:
    """Restore a missing database from its remote snapshot (ephemeral
    environments) before storage opens.

    It runs when any restore tier is configured: Lighthouse on the host's
    ``LIGHTHOUSE_API_KEY``, GCS on ``GCS_BACKUP_BUCKET``. The tiers are tried
    in that order, and the first to deliver a snapshot restores it. A tier
    answering "no snapshot" (``None``) speaks only for itself: the agent
    starts fresh only when every configured tier answers it. Lighthouse
    holds no snapshot when PayerPolicy denies it storage, since snapshots
    then go to GCS alone, and the sync service would upload an empty
    database over GCS's ``latest.db`` (#4368).

    A failed result or an exception is not that answer: the tier is retried,
    then the next configured tier is tried. A tier that fails every attempt,
    or answers "no snapshot" after a failed attempt (an earlier attempt may
    have found the snapshot it could not fetch), has not said the agent is
    new. When no tier delivers and any tier has not said so, the boot fails
    with every tier's answer. A snapshot this host cannot open still stops
    the boot at once (#4365).

    The cold start sets no clock of its own. Each download is held to the
    budget its snapshot's size buys (``transfer_budget_seconds``, #3189) and
    abandoned once it stops sending bytes for
    ``SNAPSHOT_DOWNLOAD_STALL_SECONDS``, so a 2 GB snapshot that takes twelve
    minutes restores, and a dead transfer fails its attempt (#4368).

    Fail-closed, deliberately: a brand-new or spawned agent cannot boot while
    any configured snapshot tier is unreachable, since an unreachable tier
    cannot say the agent has no snapshot. It boots once the tier answers.

    It runs in boot phase 1, ahead of a host's batch stage barrier, but no
    hosted agent reaches it without a database: ``AgentManager`` refuses to
    build an agent whose data directory lacks ``kestrel_prime.db``
    (``LocalAgentConfig.validate_runtime``), so a batch never waits on a
    restore. A process that boots one agent on its own is where it runs.
    """
    if not (
        agent._db_backend.lower() != "postgres"
        and agent.storage_path
        and not Path(agent.storage_path).exists()
    ):
        return
    from kestrel_sovereign.storage.sync.snapshot_crypto import SnapshotCryptoError
    from kestrel_sovereign.storage.sync.targets import GCSTarget, LighthouseTarget

    dest = Path(agent.storage_path)
    agent_id = agent.did or "default"
    tiers = []
    lighthouse_key = os.environ.get("LIGHTHOUSE_API_KEY")
    if lighthouse_key:
        # The host account the Lighthouse snapshot target uploads to.
        tiers.append(
            (
                "Lighthouse",
                lambda: LighthouseTarget(
                    api_key=lighthouse_key,
                    agent_id=agent_id,
                    state_dir=dest.parent,
                ),
            )
        )
    gcs_bucket = os.environ.get("GCS_BACKUP_BUCKET")
    if gcs_bucket:
        # The same target the sync service uploads to, below.
        tiers.append(
            (
                "GCS",
                lambda: GCSTarget(
                    bucket=gcs_bucket,
                    agent_id=agent_id,
                    state_dir=dest.parent,
                    project=os.environ.get("GCP_PROJECT"),
                    credentials_path=os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"),
                ),
            )
        )
    if not tiers:
        return

    answers: list[str] = []
    every_tier_empty = True
    for tier, make_target in tiers:
        tier_reason: Optional[str] = None
        for delay in (None, *COLD_START_RETRY_DELAYS_SECONDS):
            if delay is not None:
                await sleep(delay)
            try:
                result = await make_target().restore_snapshot(dest)
                reason = None if result is None or result.success else str(result.error)
            except Exception as e:
                # A snapshot this host cannot open, or one that came back as
                # an unauthenticated plaintext file (SnapshotUnauthenticatedError,
                # #4392), stops the boot at once: not retried, not a failed
                # download, never a reason to try the next tier. Starting
                # fresh would upload an empty database over it as the latest,
                # and booting on the plaintext would run the agent on state
                # anyone who can write the storage account could have chosen.
                if is_execution_control_error(e) or isinstance(e, SnapshotCryptoError):
                    raise
                result, reason = None, f"{type(e).__name__}: {e}"
            if reason is not None:
                logging.warning("Cold-start restore from %s failed: %s", tier, reason)
                tier_reason = reason
                continue
            if result is not None:
                logging.info(
                    "Cold-start: restored %s bytes from %s", result.bytes_synced, tier
                )
                return
            if tier_reason is None:
                logging.info("Cold-start: no %s snapshot found", tier)
                answers.append(f"{tier}: holds no snapshot")
            else:
                # An earlier attempt failed, so a snapshot may exist: a later
                # "none" does not make the agent new.
                every_tier_empty = False
                answers.append(f"{tier}: {tier_reason}, then answered no snapshot")
            break
        else:
            every_tier_empty = False
            answers.append(f"{tier}: {tier_reason}")
    if every_tier_empty:
        logging.info(
            "Cold-start: no snapshot on any configured tier (%s), starting fresh",
            ", ".join(tier for tier, _ in tiers),
        )
        return
    raise ColdStartRestoreError(
        f"Cold-start restore failed for agent {agent_id}: no configured tier "
        f"delivered its snapshot ({'; '.join(answers)}). Not starting it empty."
    )


class DurableShutdownContinuationError(RuntimeError):
    """The durable shutdown continuation failed again after its one retry.

    Dispatcher release and storage close are unconfirmed. Its ``__cause__`` is
    the retry's own failure, unchanged. It is a report, not a lifecycle
    outcome: nothing gates on this type, and a caller that catches
    ``RuntimeError`` handles it as before (#4322).
    """


class _BackgroundShutdownControl(RuntimeError):
    """Private strongest-source/fact inventory, not completed-worker history."""

from kestrel_sdk.hooks.base import HookEvent, HookInput

from kestrel_sovereign.a2a.scope import NativeRecipientScope
from kestrel_sovereign.a2a.task_manager import TaskManager

from kestrel_sovereign.agent import ContextBuilder, ContextManager
from kestrel_sovereign.agent.backup import BackupMixin
from kestrel_sovereign.agent.boot import (
    AgentBootError,
    BootContext,
    BootPhase,
    BootPhaseState,
    run_boot_sequence,
)
from kestrel_sovereign.agent.constitution import (
    ConstitutionMixin,
    SafeModeCause,
    safe_mode_cognition_block,
)
from kestrel_sovereign.agent.codex_reseed import (
    RESEED_GUARD_TURNS,
    ReseedDecision,
    SeedEstimateUnavailable,
    decide_reseed,
    recorded_history_plan,
)
from kestrel_sovereign.agent.context_manager import load_context_history
from kestrel_sovereign.agent.token_counter import get_token_counter
from kestrel_sovereign.agent.custody import (
    FEATURE_OWNER,
    STANDALONE_HOLD_CONTEXT,
    ReleaseOutcome,
    ResourceCustody,
    feature_resource_name,
    reported_outcome,
)
from kestrel_sovereign.agent.event_manager import EventManagerMixin
from kestrel_sovereign.agent.invocation import (
    bind_async_invocation,
    mark_current_invocation_effect_checkpointed,
    set_current_invocation_context,
)
from kestrel_sovereign.tools.effect_invocation import journal_async_invocation
from kestrel_sovereign.agent.model_preference import ModelPreferenceMixin
from kestrel_sovereign.agent.operator_signals import inject_operator_turn
from kestrel_sovereign.agent.orchestrator_engine import (
    ContextStats,
    LLMCallWatchdog,
    OrchestratorEngineMixin,
)
from kestrel_sovereign.agent.request_lifecycle import (
    RequestCompletionDisposition,
    RequestLifecycleMixin,
)
from kestrel_sovereign.agent.sleep import SleepMixin
from kestrel_sovereign.agent.streaming import (
    StreamingMixin,
    TurnPrompt,
    _snapshot_post_response_hooks,
    resolve_turn_invocation_context,
    with_turn_record,
)
from kestrel_sovereign.agent.tool_registry import ToolRegistryMixin
from kestrel_sovereign.agent.tool_allowlist import bump_registry_generation
from kestrel_sovereign.agent.turn_lifecycle import TurnLifecycleMixin
from kestrel_sovereign.mcp_apps import MCPAppsHostMixin
from kestrel_sovereign.mcp_oauth import MCPOAuthHostMixin
from kestrel_sovereign.mcp_input import MCPInputHostMixin
from kestrel_sovereign.mcp_tasks import MCPTaskHostMixin
from kestrel_sovereign.agent.turn_outcome import settle_turn_outcome
from kestrel_sovereign.bootstrap import BootstrapService, BootstrapState
from kestrel_sovereign.bootstrap.soul_durability import inspect_soul_file
from kestrel_sovereign.command_handler import CommandHandler
from kestrel_sovereign.command_policy import (
    BOOTSTRAP_ALLOWED_COMMANDS,
    bypasses_turn_queue,
    prefixed_command_token,
)
from kestrel_sovereign.execution_custody import (
    _explicit_control_chain,
    execution_native_source_error,
    execution_observation_error,
    execution_observer_cancellations,
    execution_terminal_error,
    execution_work_operation,
    is_execution_control_error,
)
from kestrel_sovereign.hooks import HooksManager, evaluate_blocking_decision
from kestrel_sovereign.security.input_guardrails import (
    append_security_addendum,
    check_prompt_injection,
    extract_raw_user_content,
    wrap_user_input,
)
from kestrel_sovereign.signals import OrderedLockManager
from kestrel_sovereign.spawn.mandate import (
    PersistedSpawnMandateExpiredError,
    SpawnMandate,
    remaining_spawn_ttl_seconds,
)
from kestrel_sovereign.storage.memory_system import MemorySystem
from kestrel_sovereign.storage.turn_provenance import (
    WakeReplyReceipt,
    turn_opener_metadata,
    wake_reply_metadata,
)
from kestrel_sovereign.verified_senders import (
    AgentMetadataRecordAnnouncements,
    SenderIdentityResolver,
    current_turn_sender,
    open_turn_sender,
    show_record_change_on_turn,
)
from kestrel_sovereign.telemetry import (
    KESTREL_AGENT_NAME,
    KESTREL_SESSION_ID,
    OI_SPAN_KIND,
    OI_SPAN_KIND_CHAIN,
    capture_turn_ids,
    turn_span,
)

if TYPE_CHECKING:
    from kestrel_sdk.native_a2a.types import AgentCard
    from kestrel_sovereign.execution_custody import ExecutionCustody
    from kestrel_sovereign.features.peers.directory import (
        PeerDirectoryRouter,
        PeerRequester,
    )
    from kestrel_sovereign.knowledge.capabilities import SemanticRuntimeCapabilities
    from kestrel_sovereign.knowledge.inference import InferenceLimits, InferenceProfile
    from kestrel_sovereign.knowledge.maintenance import SemanticMaintenanceLimits
    from kestrel_sovereign.storage import GraphNode
    from kestrel_sovereign.storage.db.postgres import PostgresBackend

# Optional ollama import (not available in remote-only containers)
try:
    import ollama
except ImportError:
    ollama = None

# Prompt file locations
SYSTEM_PROMPT_FILE = PROMPTS_DIR / "system_prompt.md"

# Maximum tool call iterations (configurable via environment variable)
# Increased to 50 for long-running tasks like code analysis and multi-step operations
MAX_TOOL_ITERATIONS = int(os.environ.get("KESTREL_MAX_TOOL_ITERATIONS", "50"))


@dataclass
class PrivacyTransitionResult:
    """Structured result for privacy-mode transitions across API and command paths."""

    message: str
    allows_cloud_llm: bool
    model_switched: Optional[dict] = None
    voice_switched: Optional[dict] = None
    biometric_warning: Optional[str] = None
    # True when the transition is data-destructive and was NOT applied — it is
    # staged as pending and the caller must confirm via confirm_privacy_transition
    # (surfaced to the user as the !confirm-privacy-mode affordance). When True,
    # no state holder changed and ``message`` is the warning explaining why.
    requires_confirmation: bool = False
    pending_mode: Optional[str] = None
    # True only when this result reflects a mode actually applied to the state
    # holders. False for a staged (requires_confirmation) result AND for a no-op
    # confirm (nothing was pending) — so a confirm endpoint/caller can tell an
    # applied transition from a no-op without parsing the message.
    applied: bool = False
    # True when an EPHEMERAL exit was REFUSED because a required no-trace purge
    # sweep failed (#2673). The agent stays in EPHEMERAL (the safe, more
    # restrictive state) and ``applied`` is False — the transition must not be
    # reported as successful. Distinct from ``requires_confirmation`` (a staged
    # data-destructive downgrade the user can still confirm).
    purge_failed: bool = False
    # True when an already-running durable explicit-fact operation won the
    # privacy linearization race. No privacy state changed; callers should
    # surface a retryable conflict rather than success or an internal error.
    retryable_conflict: bool = False
    # True when the transition was REFUSED because it could not be recorded
    # durably (#3554): the privacy record, or the model mandate the new mode
    # implies, failed to write. A mode that would not survive a restart is not
    # applied: ``applied`` is False and the agent stays in its current mode.
    persistence_failed: bool = False
    email_restart_failures: tuple[str, ...] = ()
    mode: PrivacyMode | None = None


@dataclass(frozen=True)
class _PrivacyModelPlan:
    """The model state a privacy mode implies, decided before it applies (#3554).

    Resolved and validated up front, so a transition can record it durably
    before anything in the running process changes.
    """

    # The mandate in force once the plan is installed: ``vendor``, ``model``
    # and ``route``. ``model`` None is default routing. None when the agent
    # has no LLM service, and so no mandate.
    preference: Optional[Dict[str, Optional[str]]]
    # The displaced mandate the mode holds, restored on leaving a local-only
    # mode. See ``kestrel_sovereign.agent.privacy_state``.
    saved: Optional[SavedModelPreference] = None
    # False when the plan keeps the mandate already in force.
    install: bool = False
    # What the transition reports as ``model_switched``.
    switched: Optional[dict] = None
    # Why the mandate the mode implies could not be installed, for the user.
    warning: Optional[str] = None
    # Who wrote ``preference`` (#2652): Kestrel for the local route a
    # local-only mode forces, the original writer for a mandate it restores.
    # None for a mandate already in force, which keeps its own.
    provenance: Optional[OverrideProvenance] = None


def _occupancy_text(pct: Optional[float]) -> str:
    """A codex thread's occupancy for a log line, which may be unknown."""
    return f"{pct:.1f}%" if isinstance(pct, (int, float)) else "unknown"


def _live_mandate_provenance(llm) -> Optional[OverrideProvenance]:
    """Who wrote the mandate ``llm`` has in force, when it records one."""
    reader = getattr(llm, "get_model_preference_provenance", None)
    provenance = reader() if callable(reader) else None
    return provenance if isinstance(provenance, OverrideProvenance) else None


def _mandate_triple(preference: Mapping[str, Any]) -> Dict[str, Optional[str]]:
    """``LLMService.get_model_preference()`` output as a mandate triple."""
    return {
        "vendor": preference.get("vendor"),
        "model": preference.get("model"),
        "route": preference.get("route"),
    }


async def _add_sovereign_ipfs_target_if_active(
    sync_service,
    *,
    agent_id: str,
    state_dir: Path,
    sovereign_url: Optional[str],
) -> bool:
    """Add the sovereign-operated IPFS target only when the node is reachable."""
    from kestrel_sovereign.storage.sync.health import check_sovereign_ipfs_health
    from kestrel_sovereign.storage.sync.targets import SovereignIPFSTarget, TrustTier

    health = await check_sovereign_ipfs_health(api_url=sovereign_url)
    if health.status != "active":
        logging.info(
            "Sovereign-operated IPFS backup tier %s: %s",
            health.status,
            health.message,
        )
        return False

    api_url = str(health.details.get("api_url") or sovereign_url).rstrip("/")
    return sync_service.add_remote_target(
        f"ipfs://{agent_id}",
        TrustTier.SOVEREIGN,
        lambda: SovereignIPFSTarget(
            api_url=api_url,
            agent_id=agent_id,
            state_dir=state_dir,
        ),
    )


async def _build_lighthouse_provider(
    resolve_storage,
) -> tuple[Any, Optional[str], bool]:
    """The agent's Lighthouse provider, built from ``resolve_storage()``, its
    PayerPolicy storage resolution; why there is none if building failed; and
    whether that resolution permits Lighthouse storage at all.

    A failure is logged and returned, not raised, so boot continues without
    the provider and the agent's health check can report it. That includes a
    key the agent holds but cannot read, which is never read past to the
    host's ``LIGHTHOUSE_API_KEY`` (#2874). A deferred PayerKind (for example
    Lighthouse HOST_MASTER_PROVISIONED) raises ``NotImplementedError``, which
    is surfaced explicitly rather than degraded silently.

    The permission is true once the resolution succeeds and is not ``NONE``,
    even when no provider can then be built. It gates the snapshot target
    (:func:`_add_lighthouse_snapshot_target`), which uploads with the host's
    key, not the agent's: a key the agent holds but cannot read stops the
    agent's own Lighthouse traffic, not its snapshots.
    """
    storage_permitted = False
    try:
        from kestrel_sovereign.storage.providers.lighthouse_provider import (
            lighthouse_provider_for,
        )

        resolved = await resolve_storage()
        storage_permitted = bool(resolved.enabled)
        return await lighthouse_provider_for(resolved), None, storage_permitted
    except NotImplementedError:
        raise
    except Exception as e:
        if is_execution_control_error(e):
            raise
        logging.warning(f"LighthouseProvider init failed: {e}")
        return None, f"{type(e).__name__}: {e}", storage_permitted


def _add_lighthouse_snapshot_target(
    sync_service,
    *,
    storage_permitted: bool,
    agent_id: str,
    state_dir: Optional[Path],
) -> bool:
    """Add the Lighthouse snapshot target, on the host's ``LIGHTHOUSE_API_KEY``.

    Snapshots go to the account cold-start restore searches. That restore
    runs before the agent's database exists, so it can read only the host's
    key, and a snapshot on any other account could not bring the agent back.
    The target's retention prunes that same account. The agent's sovereignty
    exports are not the target's: its Lighthouse provider publishes, thins
    and checks them on the account its PayerPolicy resolves, which need not
    be this one (#2874).

    Honors PayerPolicy.storage: when the policy does not permit Lighthouse
    storage (``NONE``, or a resolution that failed) there is no target, so
    the policy that gates live storage gates snapshot uploads too. Without a
    host key there is no target either.

    The target prunes under the service's own retention policy before an
    upload that would take the account past ``[backup.quota] threshold``
    (#3894).
    """
    from kestrel_sovereign.storage.sync.quota import load_quota_threshold
    from kestrel_sovereign.storage.sync.targets import LighthouseTarget, TrustTier

    api_key = os.environ.get("LIGHTHOUSE_API_KEY")
    if not storage_permitted or not api_key:
        return False
    return sync_service.add_remote_target(
        f"lighthouse://{agent_id}",
        TrustTier.DELEGATED,
        lambda: LighthouseTarget(
            api_key=api_key,
            agent_id=agent_id,
            state_dir=state_dir,
            retention_policy=sync_service.retention_policy,
            quota_threshold=load_quota_threshold(),
        ),
    )


# Maximum chars for a single tool result before truncation
MAX_TOOL_RESULT_CHARS = int(os.environ.get("KESTREL_MAX_TOOL_RESULT_CHARS", "8000"))

# Reserve this fraction of context for the LLM response + next tool call
CONTEXT_RESERVE_FRACTION = 0.2

# Diminishing returns detection — stop loops producing negligible output
# Minimum output tokens per reasoning-only iteration (no tool calls)
KESTREL_DIMINISHING_THRESHOLD = int(os.environ.get("KESTREL_DIMINISHING_THRESHOLD", "500"))
# Consecutive low-delta reasoning-only iterations before stopping
KESTREL_MAX_LOW_DELTA = int(os.environ.get("KESTREL_MAX_LOW_DELTA", "5"))
# Stop if iteration count exceeds this percentage of max_iterations budget
KESTREL_BUDGET_STOP_PCT = int(os.environ.get("KESTREL_BUDGET_STOP_PCT", "90"))

# Overall internal budget for the *fallible prefix* of whole-agent shutdown
# (#2409). Kept coherent with the production outer deadline: the CLI/server/
# AgentManager paths all wrap agent.shutdown() in
# asyncio.wait_for(..., timeout=SHUTDOWN_TIMEOUT). If the internal per-step
# bounds summed higher than that outer deadline, a single hung early step
# could consume the whole outer budget and the outer wait_for — not our own
# composition — would be what stops us, starving every later step. So the
# internal sweep budget defaults to the SAME value as the production outer
# deadline (override with KESTREL_AGENT_SHUTDOWN_TIMEOUT_S) and every fallible
# step is bounded against a shared deadline derived from it.
KESTREL_AGENT_SHUTDOWN_TIMEOUT_S = float(
    os.environ.get("KESTREL_AGENT_SHUTDOWN_TIMEOUT_S", str(SHUTDOWN_TIMEOUT))
)

# Headroom carved out of the sweep budget for the durable cleanup tail
# (background tasks, memory, owed-snapshot record, storage close). The fallible
# prefix may only spend budget up to (deadline - this reserve), so the
# durable tail always has time to run *within* the outer deadline instead of
# relying on the outer wait_for cancellation to trigger it.
KESTREL_SHUTDOWN_DURABLE_RESERVE_S = float(
    os.environ.get("KESTREL_SHUTDOWN_DURABLE_RESERVE_S", "1.0")
)

# Per-feature *cap* for the whole-agent shutdown sweep (#2409). A single
# feature that hangs in shutdown() must not stall the sweep or starve the
# durable cleanup tail (background tasks, memory, owed-snapshot record, storage
# close); once this elapses the feature is abandoned and the sweep moves on.
# The effective bound is min(this cap, fair share of the remaining sweep
# budget) — see shutdown() — so this cap never lets one feature exceed its
# slice of the coherent deadline above.
KESTREL_FEATURE_SHUTDOWN_TIMEOUT_S = float(
    os.environ.get("KESTREL_FEATURE_SHUTDOWN_TIMEOUT_S", "30")
)

# Minimum per-step guard (seconds) for the durable cleanup tail. Even when the
# budget is nearly exhausted, each durable step (background-task cleanup,
# memory, owed-snapshot record, storage close) gets at least this nonzero attempt so
# data is never silently dropped for lack of a sliver of time. The tail is
# still bounded overall: a step that exceeds its guard is ABANDONED (not
# awaited — so a coroutine that suppresses cancellation cannot hang the tail
# past this guard), logged at WARNING, and the shutdown is reported as
# *degraded* — never as "completed".
KESTREL_SHUTDOWN_TAIL_MIN_STEP_S = float(
    os.environ.get("KESTREL_SHUTDOWN_TAIL_MIN_STEP_S", "0.5")
)

# Fraction of the EPHEMERAL shutdown-purge budget reserved for the durable
# purge-FAILURE audit write (#2673). When the purge times out or errors, the
# audit is the operator's evidence that the no-trace contract could not be
# certified — but a locked/hung audit DB must not blow the shutdown budget. So
# the audit tail is carved OUT of the same supplied budget (never added on top):
# the purge gets ``1 - fraction`` and the audit gets the remainder, keeping the
# whole operation bounded by the budget the caller supplied. A healthy audit
# store writes in well under its slice; a hung one is abandoned and the lost
# evidence is logged at ERROR.
KESTREL_SHUTDOWN_AUDIT_TAIL_FRACTION = float(
    os.environ.get("KESTREL_SHUTDOWN_AUDIT_TAIL_FRACTION", "0.25")
)


def _raise_unexpected_lifecycle_exception_group(
    error: BaseExceptionGroup,
) -> None:
    """Propagate process-control leaves from an owned lifecycle outcome."""

    _expected, unexpected = error.split((asyncio.CancelledError, Exception))
    if unexpected is not None:
        if is_execution_control_error(error):
            # Propagate process-control leaves without filtering away an
            # independent original native source from this finite envelope.
            raise error
        raise unexpected


def _dispatcher_release_outcome(result: object) -> ReleaseOutcome:
    """What a ``shutdown_durable_delivery()`` that returned ``result`` reports.

    It returns ``False`` while live cognition still fences its delivery, so
    that release is not done (#3522).
    """
    if result is False:
        return ReleaseOutcome.RETAINED
    return reported_outcome(result)


class FeatureRoutesRequireStartup(RuntimeError):
    """A new feature declares web routes the running host has yet to mount."""


def require_feature_lifecycle_integrity(agent: object) -> None:
    """A failed original generation cannot grant a new activation or READY."""
    if getattr(agent, "_feature_lifecycle_integrity_uncertain", False) is True:
        control = vars(agent).get("_feature_lifecycle_control")
        if control is not None:
            from kestrel_sovereign.execution_custody import retained_execution_error
            raise retained_execution_error(control)
        raise RuntimeError("feature lifecycle integrity requires verified repair")


def _retain_feature_lifecycle_safe_mode(agent: object, reason: str, *errors) -> None:
    """Synchronous fail-closed state, including context refresh without await.

    The async lifecycle owner persists this state separately. Neither a failed
    persistence attempt nor a synchronous caller can reopen native uncertainty.
    Only native originals enter the shared latch; caller withdrawal is finite.
    """
    agent._feature_lifecycle_integrity_uncertain = True
    agent._feature_lifecycle_repair_verified = False
    agent._safe_mode = True
    agent._safe_mode_reason = reason
    agent._safe_mode_cause = SafeModeCause.FEATURE_LIFECYCLE_UNCERTAIN.value
    agent._feature_lifecycle_control = execution_native_source_error(
        vars(agent).get("_feature_lifecycle_control"), *errors,
    )


async def enter_feature_lifecycle_safe_mode(agent: object, reason: str, *errors, features=()) -> None:
    """One fail-closed transition for activation, restoration and config repair.

    Native control belongs to the original generation, not a later attempt to
    reconstruct it. Ordinary foreign feature/config exceptions are not copied
    into a public cause. Persistence failure cannot clear the in-memory latch.
    """
    cause = SafeModeCause.FEATURE_LIFECYCLE_UNCERTAIN.value
    _retain_feature_lifecycle_safe_mode(agent, reason, *errors)
    controls, withdrawals = [], []
    def retain_failure(error):
        if is_execution_control_error(error):
            controls.append(error)
        elif isinstance(error, asyncio.CancelledError):
            withdrawals.append(error)
        elif isinstance(error, BaseExceptionGroup):
            _raise_unexpected_lifecycle_exception_group(error)
            withdrawals.extend(execution_observer_cancellations(error))
    for error in errors:
        retain_failure(error)
    quarantine = getattr(agent, "_quarantine_feature_contributions", None)
    for feature in features:
        feature.enabled = False
        if callable(quarantine):
            try:
                quarantine(feature)
            except (Exception, asyncio.CancelledError, BaseExceptionGroup) as error:
                retain_failure(error)
    try:
        enter = getattr(agent, "enter_safe_mode", None)
        if callable(enter):
            result = enter(reason, cause=cause)
            if inspect.isawaitable(result):
                await result
    except (Exception, asyncio.CancelledError, BaseExceptionGroup) as error:
        retain_failure(error)
    finally:
        _retain_feature_lifecycle_safe_mode(agent, reason, *controls)
    withdrawals.extend(
        error for control in controls for error in _explicit_control_chain(control)
        if isinstance(error, asyncio.CancelledError)
        and not is_execution_control_error(error)
        and all(error is not prior for prior in withdrawals)
    )
    terminal = execution_terminal_error(
        agent._feature_lifecycle_control, *controls, *withdrawals, retain_originals=True,
        isolate_control_originals=True,
    )
    if terminal is not None:
        raise terminal


async def await_lifecycle_task_completion(
    task: "asyncio.Future[object]",
    *,
    withdrawals: list[BaseException] | None = None,
) -> tuple[bool, BaseException | None]:
    """Drive one lifecycle task to a terminal state despite caller cancellation.

    A shutdown owner can be cancelled repeatedly while the task it owns still
    has to release a durable owner or close SQLite.  ``shield`` preserves that
    work; this helper preserves the *join*.  The returned boolean records
    cancellation of the joiner, while the second item reports the task's
    terminal outcome without confusing a task-cancellation with a fresh
    cancellation of the lifecycle owner.

    Finite lifecycle boundaries may supply a caller-local withdrawal list.
    It receives the SAME original observation, not a reconstructed exception;
    it must never be installed on a shared writer/manager history latch.
    """
    from kestrel_sovereign._async_ownership import await_owned_task

    # The completion-only waiter never consumes the task's first cancellation
    # exception. That first retrieval may carry irreversible control evidence.
    joiner = asyncio.current_task()
    cancelled = bool(joiner is not None and joiner.cancelling())
    outcome = await await_owned_task(task)
    if withdrawals is not None and outcome.cancellation is not None:
        if all(prior is not outcome.cancellation for prior in withdrawals):
            withdrawals.append(outcome.cancellation)
    cancelled = cancelled or outcome.cancellation is not None
    failure = outcome.error
    if any(error is not None and is_execution_control_error(error)
           for error in (failure, outcome.cancellation)):
        from kestrel_sovereign.execution_custody import execution_finite_error
        failure = execution_finite_error(failure, outcome.cancellation)
    if isinstance(failure, BaseExceptionGroup):
        # A task can already be terminal when this helper is entered, in which
        # case the loop above never observes its raised group.
        _raise_unexpected_lifecycle_exception_group(failure)
    elif failure is not None and not isinstance(failure, (Exception, asyncio.CancelledError)):
        raise failure
    return cancelled, failure


def agent_shutdown_completion_owners(
    agent: object, *, include_continuation: bool = True,
    observed_errors: tuple[BaseException, ...] = (),
) -> tuple[asyncio.Future, ...]:
    """Original cleanup owners, never an authority or retirement ACK."""
    from kestrel_sovereign.execution_custody import execution_cleanup_debts

    state = vars(agent)
    candidates = list(state.get("_durable_shutdown_tail_tasks", ()))
    if include_continuation:
        candidates.append(state.get("_durable_shutdown_continuation"))
    from kestrel_sovereign.host_features.context import host_context_cleanup_owners

    candidates.extend(host_context_cleanup_owners(state.get("_standalone_hold_context")))
    for error in (state.get("_shutdown_control"), *observed_errors):
        candidates.extend(owner for _resource, owner in execution_cleanup_debts(error))
    owners = []
    for owner in candidates:
        if isinstance(owner, asyncio.Future) and all(owner is not prior for prior in owners):
            owners.append(owner)
    return tuple(owners)


def prepare_hosted_agent_shutdown(agent, scope, *, reason: str):
    """Revoke the host-owned generation now and return its shutdown operation.

    Keep the optional one-use privacy handoff local to this shutdown. Neither
    the agent's ordinary storage nor its children receive cleanup authority.
    Even a rejected handoff must run the agent's mandatory resource tail.
    """
    from kestrel_sovereign.storage.db.ephemeral_cleanup import _HostedEphemeralRetirement

    if getattr(agent, "_privacy_mode", None) is not PrivacyMode.EPHEMERAL:
        scope.revoke(reason)
        return agent.shutdown
    try:
        retirement = _HostedEphemeralRetirement(agent, scope, reason=reason)
    except BaseException as error:
        retirement = error
    return partial(KestrelAgent.shutdown, agent, _ephemeral_retirement=retirement)


async def await_agent_shutdown_completion(
    agent: object, *, prior_error: BaseException | None = None,
    withdrawals: list[BaseException] | None = None,
    finite_errors: list[BaseException] | None = None,
) -> bool:
    """Join the actual shutdown waiter and any accepted-but-unreturned owner.

    An outer multi-owner boundary can collect unreduced finite originals.
    Otherwise retain the existing ordinary terminal-selection contract.
    """
    from kestrel_sovereign._async_ownership import (
        OwnedTaskAdmission, create_owned_task, owned_task_join_ancestors,
        pending_owned_retirement_error,
    )
    from kestrel_sovereign.execution_custody import execution_finite_error

    cancelled = False
    errors = [prior_error] if prior_error is not None else []
    observed = withdrawals if withdrawals is not None else []
    async def join_original(task):
        nonlocal cancelled
        try:
            join_cancelled, failure = await await_lifecycle_task_completion(task, withdrawals=observed)
        except BaseException as error:
            # An unexpected control leaf is terminal evidence, not permission
            # to skip independent owners or discard an earlier admission error.
            errors.append(error)
        else:
            cancelled = cancelled or join_cancelled
            if failure is not None:
                errors.append(failure)
    waiter = getattr(agent, "wait_for_shutdown_completion", None)
    if callable(waiter):
        admission, task, creation_failed = OwnedTaskAdmission(), None, False
        try:
            completion = waiter()
            if inspect.isawaitable(completion):
                if isinstance(completion, asyncio.Future):
                    task = completion
                else:
                    try:
                        task = create_owned_task(completion, retain_originals=True, admission=admission)
                    except BaseException as opening:
                        creation_failed = True
                        task = admission.task
                        errors.append(opening)
                if task is not None:
                    await join_original(task)
        except BaseException as error:
            errors.append(error)
        if creation_failed:
            # The receipt's gate can refuse the new waiter before entry. That
            # does not retire existing native work. Join each original owner
            # directly, never allocate a replacement cleanup attempt.
            joined = set()
            while True:
                owners = tuple(owner for owner in agent_shutdown_completion_owners(
                    agent, observed_errors=tuple(errors),
                ) if owner is not task and owner not in joined)
                if not owners:
                    break
                for owner in owners:
                    joined.add(owner)
                    if owner is asyncio.current_task() or owner in owned_task_join_ancestors():
                        debt = pending_owned_retirement_error(agent, (owner,), message="original shutdown owner still owns reentrant cleanup")
                        if debt is not None:
                            errors.append(debt)
                    else:
                        await join_original(owner)
                # Joining can publish original child debts even when the
                # parent's terminal observer could not publish its callback.
    if finite_errors is not None:
        finite_errors.extend(errors)
        finite_errors.extend(value for value in observed if all(value is not old for old in finite_errors))
        return cancelled
    failure = execution_finite_error(*errors, *observed, retain_originals=True, isolate_control_originals=True)
    if failure is not None:
        if not isinstance(failure, asyncio.CancelledError) or is_execution_control_error(failure):
            raise failure
    return cancelled


def _host_authority_deadline_identity(mandate: SpawnMandate) -> tuple[object, ...]:
    """Return the immutable signed fields that identify one expiry owner."""

    return (
        mandate.parent_did,
        mandate.child_did,
        mandate.parent_signature,
        mandate.created_at,
        mandate.ttl_seconds,
    )


def _expire_host_authority(
    agent: object,
    owner_task: Optional[asyncio.Task],
    *,
    raising_task: Optional[asyncio.Task] = None,
) -> None:
    """Record one host-authority expiry, notify the host, and cancel the owner.

    ``raising_task`` is the task raising the precise expiry synchronously; it
    already owns that exception and its rollback. Neither this watchdog nor
    the host's expiry callback cancels it: the cancellation would escape at an
    unrelated later await after it catches the expiry. The timer passes no
    raising task.
    """

    state = vars(agent)
    state["_host_authority_boot_expired"] = True
    expiry_callback = state.get("_host_authority_expiry_callback")
    if callable(expiry_callback):
        expiry_callback(agent, raising_task=raising_task)
    if (
        owner_task is not None
        and owner_task is not raising_task
        and state.get("_host_authority_active_boot_task") is owner_task
        and not owner_task.done()
    ):
        owner_task.cancel()


def arm_host_authority_deadline(
    agent: object,
    mandate: SpawnMandate,
) -> Optional[float]:
    """Arm one exact signed TTL before boot/admission can await more work.

    The host owns this watchdog from the instant an ephemeral receipt is
    adopted or signed until ``SpawnedAgentLifecycle`` adopts the same signed
    ``created_at`` at governance commit.  It deliberately operates on the
    concrete candidate object rather than requiring a fully initialized
    ``KestrelAgent`` so crash repair can establish custody inside the early
    host-authority preflight.
    """

    if not isinstance(mandate, SpawnMandate) or not mandate.parent_signature:
        return None
    if mandate.ttl_seconds <= 0:
        return None

    identity = _host_authority_deadline_identity(mandate)
    state = vars(agent)
    if state.get("_host_authority_boot_expired") is True:
        raise PersistedSpawnMandateExpiredError(
            "Persisted spawn mandate expired during active host admission"
        )
    existing = state.get("_host_authority_boot_deadline_handle")
    if isinstance(existing, asyncio.TimerHandle):
        if state.get("_host_authority_deadline_identity") != identity:
            raise RuntimeError(
                "Refusing to replace an active host-authority deadline"
            )
        if existing.cancelled():
            raise RuntimeError(
                "Host-authority deadline was cancelled without custody transfer"
            )
        return existing.when()

    remaining = remaining_spawn_ttl_seconds(
        mandate.created_at,
        mandate.ttl_seconds,
    )
    owner_task = asyncio.current_task()
    state["_host_authority_active_boot_task"] = owner_task
    state["_host_authority_deadline_identity"] = identity
    state["_host_authority_boot_expired"] = False

    if remaining <= 0:
        # This synchronous caller already owns the expiry exception and its
        # rollback. Cancelling it as well would leave a latent cancellation
        # that escapes at an unrelated later await after the caller catches the
        # precise expiry error.
        _expire_host_authority(agent, owner_task, raising_task=owner_task)
        raise PersistedSpawnMandateExpiredError(
            "Persisted spawn mandate expired before active host admission"
        )

    loop = asyncio.get_running_loop()
    deadline = loop.time() + remaining
    state["_host_authority_boot_deadline_handle"] = loop.call_at(
        deadline,
        _expire_host_authority,
        agent,
        owner_task,
    )
    state["_host_authority_deadline_monotonic"] = deadline
    return deadline


def expire_host_authority_deadline(agent: object) -> None:
    """Expire an armed watchdog now, for a stage check that found it elapsed.

    That check raises ``PersistedSpawnMandateExpiredError`` synchronously and
    its task rolls the candidate back, while the watchdog for the same
    deadline is due. Left armed, the watchdog fires at the rollback's first
    await and cancels that task, so its caller receives a ``CancelledError``
    nothing requested (#3629). The rule is the one ``arm_host_authority_deadline``
    applies to an already-elapsed lifetime: the task raising the expiry is not
    cancelled. An owner that is some other task is cancelled, as the timer
    would have cancelled it.

    Call it from the task that raises the expiry.
    """

    state = vars(agent)
    deadline_handle = state.get("_host_authority_boot_deadline_handle")
    if (
        not isinstance(deadline_handle, asyncio.TimerHandle)
        or state.get("_host_authority_boot_expired") is True
    ):
        return
    deadline_handle.cancel()
    _expire_host_authority(
        agent,
        state.get("_host_authority_active_boot_task"),
        raising_task=asyncio.current_task(),
    )


def disarm_host_authority_deadline(agent: object) -> None:
    """Retire the temporary watchdog after lifecycle or rollback takes custody."""

    state = vars(agent)
    deadline_handle = state.get("_host_authority_boot_deadline_handle")
    if isinstance(deadline_handle, asyncio.TimerHandle):
        deadline_handle.cancel()
    state["_host_authority_boot_deadline_handle"] = None
    state.pop("_host_authority_deadline_identity", None)
    state.pop("_host_authority_deadline_monotonic", None)
    state.pop("_host_authority_expiry_callback", None)
    state.pop("_host_authority_active_boot_task", None)


def _resolve_shutdown_budget(
    minimum_tail_reserve: float = 0.0,
) -> tuple[float, float]:
    """Resolve ``(prefix_budget, tail_reserve)`` for whole-agent shutdown.

    Both values are clamped and validated against the production outer
    deadline (``SHUTDOWN_TIMEOUT``) so the internal deadline composition can
    never be incoherent:

    * The total internal budget is clamped to at most ``SHUTDOWN_TIMEOUT``.
      An override above it would let the outer ``wait_for`` (not our own
      composition) be what stops us, starving later steps and the durable
      tail; the mismatch is logged at WARNING and reconciled by clamping.
    * The configured durable-tail reserve is clamped into
      ``[min_step, total / 2]`` so the tail always has a nonzero, honest
      window and the fallible prefix normally keeps the majority of the
      budget.  A backend may require a larger minimum reservation for an
      owned resource to complete shutdown safely; that declared requirement
      wins, while the total remains bounded by the production outer deadline.

    ``minimum_tail_reserve`` is an optional, backend-owned contract such as
    SQLite's aiosqlite worker termination window.  It is deliberately not
    part of the generic SDK storage interface: a backend that does not expose
    it keeps the existing shutdown allocation unchanged.

    Returns ``(prefix_budget, tail_reserve)``.  The prefix can be zero only
    when an operator configures an outer budget too small to leave time for a
    safety-critical backend close; the total still never exceeds the outer
    deadline.
    """
    outer = float(SHUTDOWN_TIMEOUT)
    total = KESTREL_AGENT_SHUTDOWN_TIMEOUT_S
    if total <= 0:
        total = outer
    if total > outer:
        logging.warning(
            "KESTREL_AGENT_SHUTDOWN_TIMEOUT_S=%.2fs exceeds the production "
            "outer shutdown deadline (%.2fs); clamping to keep the internal "
            "deadline coherent with the outer wait_for.",
            total,
            outer,
        )
        total = outer

    max_reserve = total / 2.0
    reserve = KESTREL_SHUTDOWN_DURABLE_RESERVE_S
    if reserve >= total:
        logging.warning(
            "KESTREL_SHUTDOWN_DURABLE_RESERVE_S=%.2fs >= internal shutdown "
            "budget %.2fs; clamping the durable reserve to %.2fs so the "
            "fallible prefix keeps a nonzero budget.",
            reserve,
            total,
            max_reserve,
        )
        reserve = max_reserve
    reserve = min(max(reserve, 0.0), max_reserve)
    if reserve <= 0.0:
        reserve = min(KESTREL_SHUTDOWN_TAIL_MIN_STEP_S, max_reserve)

    required_tail = max(0.0, minimum_tail_reserve)
    if required_tail > total:
        logging.warning(
            "Storage close requires %.2fs but the production shutdown "
            "budget is %.2fs; reserving the complete bounded budget for the "
            "durable tail.",
            required_tail,
            total,
        )
        required_tail = total
    reserve = max(reserve, required_tail)

    prefix_budget = max(0.0, total - reserve)
    return prefix_budget, reserve


def _minimum_storage_close_timeout(storage: Any) -> float:
    """Read an optional backend-owned storage-close reservation safely.

    Generic and non-SQLite storages deliberately do not need to implement the
    extension.  Treat malformed values as no reservation rather than letting a
    mock/proxy attribute change the shutdown budget or make it unbounded.
    """
    try:
        value = getattr(storage, "minimum_close_timeout_s", 0.0)
    except (AttributeError, TypeError, ValueError):
        return 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    value = float(value)
    return value if math.isfinite(value) and value > 0.0 else 0.0


def _storage_preclose(storage: Any):
    """Return storage's optional bounded pre-close operation, if available.

    ``AsyncStorage`` uses this hook to dispose a cached SQLAlchemy engine
    before closing its primary backend connection.  Keeping that unbounded
    external-resource work out of the primary close step preserves SQLite's
    aiosqlite worker-drain reservation.  Generic storage implementations keep
    their existing one-step close behavior.
    """
    try:
        dispose = getattr(storage, "dispose_cached_sqla_factory", None)
    except (AttributeError, TypeError, ValueError):
        return None
    return dispose if callable(dispose) else None


def _minimum_storage_preclose_timeout(storage: Any) -> float:
    """Read the optional cached-SQLAlchemy close reservation safely."""
    try:
        value = getattr(storage, "minimum_sqla_factory_close_timeout_s", 0.0)
    except (AttributeError, TypeError, ValueError):
        return 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    value = float(value)
    return value if math.isfinite(value) and value > 0.0 else 0.0


def _minimum_storage_potential_preclose_timeout(storage: Any) -> float:
    """Read a late-created SQLAlchemy factory's close reservation safely.

    Feature shutdown may lazily construct a factory after whole-agent
    shutdown has allocated its durable-tail deadline.  SQLite storage exposes
    this potential reservation independently of the current cache; older or
    generic storage implementations fall back to the currently cached value.
    """
    try:
        value = getattr(
            storage,
            "minimum_potential_sqla_factory_close_timeout_s",
            0.0,
        )
    except (AttributeError, TypeError, ValueError):
        value = 0.0
    if not isinstance(value, bool) and isinstance(value, (int, float)):
        value = float(value)
        if math.isfinite(value) and value > 0.0:
            return value
    return _minimum_storage_preclose_timeout(storage)


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def _resolve_sync_enabled(explicit: Optional[bool] = None) -> bool:
    """Resolve whether lifecycle SyncService side effects are enabled."""
    if explicit is not None:
        return explicit

    env_val = os.environ.get("KESTREL_SYNC_ENABLED")
    if env_val is None:
        return True

    normalized = env_val.strip().lower()
    if normalized in ("0", "false", "no", "off"):
        return False
    if normalized in ("1", "true", "yes", "on"):
        return True

    logging.warning(
        "Invalid KESTREL_SYNC_ENABLED value %r; defaulting to enabled",
        env_val,
    )
    return True


@dataclass(frozen=True)
class _BootstrapReply:
    """Bootstrap's visible reply and the exact rows it actually persisted."""

    content: str
    user_message_id: int | None
    assistant_message_id: int | None


class KestrelAgent(
    ConstitutionMixin,
    StreamingMixin,
    BackupMixin,
    SleepMixin,
    OrchestratorEngineMixin,
    ToolRegistryMixin,
    ModelPreferenceMixin,
    EventManagerMixin,
    RequestLifecycleMixin,
    TurnLifecycleMixin,
    MCPAppsHostMixin,
    MCPOAuthHostMixin,
    MCPInputHostMixin,
    MCPTaskHostMixin,
):
    """
    The Kestrel Agent orchestrates memory, reasoning, and actions, bound by the Kestrel Constitution.
    """

    #: Features refused activation because a contribution clashed with an
    #: already-registered key. Class-level so `/health/detailed` can be asked
    #: before boot has run and get "none refused" rather than an attribute
    #: error — an absent answer must not read as a clean one (#2951).
    rejected_feature_contributions: tuple = ()
    host_service_operation_api_version = 1
    host_service_identity_api_version = 1

    def __init__(
        self,
        did: str,
        storage_path: Optional[str] = None,
        llm_service: Optional[LLMService] = None,
        privacy_mode: PrivacyMode = PrivacyMode.NORMAL,
        pg_pool=None,
        *,
        database_url: Optional[str] = None,
        db_backend: Optional[str] = None,
        shared_postgres_advisory_backend: Optional["PostgresBackend"] = None,
        execution_custody: Optional["ExecutionCustody"] = None,
        allowed_features: Optional[set] = None,
        sync_enabled: Optional[bool] = None,
        payer_policy=None,
        host_db=None,
        host_context_clause_registry=None,
        host_service_resolver=None,
        hosted_telegram_route_attestation_resolver: Any = None,
        peer_directory_router: Optional["PeerDirectoryRouter"] = None,
        peer_requester: Optional["PeerRequester"] = None,
        isolated_feature_data_dir: Optional[Path] = None,
        isolated_runtime_root: Optional[str | os.PathLike[str]] = None,
        isolated_runtime_namespace: Optional[str | os.PathLike[str]] = None,
        isolated_runtime_legacy_root: Optional[str | os.PathLike[str]] = None,
        isolated_runtime_hosted: bool = False,
        isolated_runtime_idle_timeout_seconds: Optional[float] = None,
        isolated_runtime_idle_timeouts: Optional[Mapping[str, Optional[float]]] = None,
        isolated_runtime_telemetry_observer: Optional[Callable[[Any], Any]] = None,
        sovereign_trust_root_path: Optional[str] = None,
        constitution_source_descriptor_path: Optional[str] = None,
        identity_export_dir: Optional[Path] = None,
        semantic_inference_profile: Optional["InferenceProfile"] = None,
        semantic_inference_limits: Optional["InferenceLimits"] = None,
        semantic_maintenance_limits: Optional["SemanticMaintenanceLimits"] = None,
        semantic_capabilities: Optional["SemanticRuntimeCapabilities"] = None,
        semantic_inference_configured: bool = False,
        semantic_maintenance_configured: bool = False,
        semantic_capabilities_configured: bool = False,
        semantic_maintenance_allow_prior_verified_snapshot: bool = False,
    ):
        """
        Initializes the agent with memory and reasoning capabilities.
        # Bedrock for Sovereign Companions: Human-led, no-loss persistence.

        Args:
            did: The agent's own DID (e.g., 'did:pkh:...'), used for self-discovery.
            storage_path: Path to the database file for SQLite storage.
            llm_service: The service that provides access to foundational models.
            privacy_mode: Privacy mode for this session.
            pg_pool: Optional PostgreSQL pool for feedback feature.
            database_url: PostgreSQL connection string (for postgres backend).
                With ``pg_pool``, an explicitly supplied value also configures
                the separate scheduler advisory-lock pool.  An ambient
                ``KESTREL_DATABASE_URL`` does not replace the connection recipe
                copied from the supplied pool.
            db_backend: Database backend type ('sqlite' or 'postgres').
                       Defaults to KESTREL_DB_BACKEND env var or 'sqlite'.
            shared_postgres_advisory_backend: Optional trusted host
                       ``PostgresBackend`` wrapping the exact same ``pg_pool``.
                       Hosted child agents delegate session advisory locks to
                       its one bounded pool. The host owns its lifecycle;
                       standalone agents omit this and retain a private pool.
            allowed_features: Optional set of feature class names to load.
                       If None, all discovered features are loaded.
                       Mandatory features always load regardless.
            sync_enabled: Enables lifecycle SyncService snapshots. Defaults to
                       KESTREL_SYNC_ENABLED env var, or enabled when unset.
            payer_policy: Optional ``kestrel_sdk.payer_policy.PayerPolicy`` to
                       use for credential resolution at init. When provided, it
                       overrides ``load_policy_from_toml()`` — lets a multi-tenant
                       host embed agents with a programmatic per-agent policy
                       instead of an on-disk ``kestrel.toml``.
            host_db: Optional host-level ``AsyncDatabase`` holding the operator's
                       HostKeyStorage masters. When provided, it overrides the
                       on-disk SQLite ``host.db`` lookup (``open_host_db``) — lets
                       a host on Postgres supply the host db directly (e.g.
                       ``AsyncDatabase.from_pool(pg_pool)``). The caller owns its
                       lifecycle; the agent does not close it.
            host_context_clause_registry: Optional host-feature context registry.
                       Its immutable clauses are combined with this agent's own
                       contribution registry without sharing agent-local clauses
                       with any peer.
            hosted_telegram_route_attestation_resolver: Optional host-owned
                       pre-initialize resolver for a Telegram route already
                       provisioned outside Core. It supplies typed ledger
                       evidence before isolated feature discovery can start
                       the child handshake; Core never provisions provider
                       HTTP/webhooks through this seam.
            peer_directory_router: Optional hosted peer-directory/router.  When
                       supplied it replaces the local multi-agent HTTP adapter
                       used by ``PeersFeature``.
            peer_requester: Host-authenticated stable requester identity plus
                       opaque authorization scope for ``peer_directory_router``.
                       This is injected by the embedding runtime, never derived
                       from a tool caller or user-id field.
            isolated_feature_data_dir: Optional host-owned per-agent directory
                       retained for standalone embedding compatibility. Hosted
                       and multi-tenant factories must use the explicit root /
                       namespace contract below instead.
            isolated_runtime_root: Host-owned root for isolated-feature mutable
                       runtime state. Hosted factories must pair this with
                       ``isolated_runtime_namespace``.
            isolated_runtime_namespace: Canonical relative tenant/agent
                       namespace below ``isolated_runtime_root``. The runtime
                       validates it and securely binds it to this agent DID.
            isolated_runtime_legacy_root: Explicit, agent-scoped location of
                       the released hosted feature runtime layout. Managed
                       factories may supply this only to adopt existing
                       ``feature_venvs/<ClassName>`` state into the new
                       namespace; it is never a runtime fallback.
            isolated_runtime_hosted: Declares that this agent shares a host
                       runtime. Discovery of an isolated feature fails closed
                       unless an explicit root and namespace were supplied.
            isolated_runtime_idle_timeout_seconds: Optional positive per-feature
                       inactivity deadline for hosted isolated children.
            isolated_runtime_idle_timeouts: Optional feature-class overrides;
                       a None value disables retirement for that feature.
            isolated_runtime_telemetry_observer: Optional host callback receiving
                       sanitized snapshots for this exact agent only.
            sovereign_trust_root_path: Optional operator-owned JSON DID-document
                       path used to authorize constitution reanchor artifacts.
                       When omitted, the shared resolver reads
                       ``KESTREL_SOVEREIGN_TRUST_ROOT_PATH``. The graph database
                       is never a trust-root source.
            constitution_source_descriptor_path: Optional operator-owned,
                       Sovereign-signed governing-constitution source
                       descriptor (#2553). When omitted, the shared resolver
                       reads ``KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH``;
                       when neither is set the packaged constitution governs.
                       The graph database never selects the governing source.
            identity_export_dir: Optional per-agent local identity export
                       directory. Multi-agent hosts resolve this before agent
                       construction so it never depends on process CWD.
            semantic_inference_profile: Parsed, exact semantic materialization
                       profile injected by a managed agent configuration.
            semantic_inference_limits: Parsed, bounded materialization limits
                       injected with the selected profile.  The limits remain
                       operator configuration rather than service constants.
            semantic_maintenance_limits: Parsed bounded validation, audit,
                       and report budget for post-consolidation maintenance.
            semantic_inference_configured: Whether the managed configuration
                       explicitly supplied the profile, including an explicit
                       disabled profile. When true it takes precedence over a
                       legacy per-agent kestrel.toml block.
            semantic_maintenance_configured: Whether the managed
                configuration explicitly supplied maintenance limits.
                When true it takes precedence over a legacy per-agent
                kestrel.toml block, even when inference is disabled.
            semantic_maintenance_allow_prior_verified_snapshot: Explicit
                operator policy allowing scheduled training to use a prior
                complete maintenance snapshot for the active capability.
        """
        self.did = did
        from kestrel_sovereign.execution_custody import (
            ExecutionCustody,
            require_execution_work,
        )

        if execution_custody is not None and not isinstance(execution_custody, ExecutionCustody):
            raise TypeError("execution_custody must be Core ExecutionCustody")
        self._execution_custody = execution_custody
        require_execution_work(self)
        # Resident services belong to the immutable runtime, not the short
        # scheduler/request admission that happened to cause its cold boot.
        self._runtime_publication_ready = asyncio.Event()
        self._maintenance_boot = False
        self._maintenance_expected_features = None
        # Production launchers bind the fleet control store before initialize.
        # Direct construction remains supported for embedding/tests; only an
        # explicit binding activates the durable turn-start admission seam.
        self._hold_store = None
        self._standalone_hold_context = None
        self._privacy_mode = privacy_mode
        self.storage_path = storage_path
        # This process's record that it serves the agent (#3522): written as
        # boot starts, removed only once every resource the agent acquired has
        # a confirmed release in ``_custody``.
        self._serving_record = None
        self._custody = ResourceCustody()
        self._unreleased_features: list[tuple[Optional[str], Feature]] = []
        effective_db_backend = db_backend or os.environ.get(
            "KESTREL_DB_BACKEND", "sqlite"
        )
        if execution_custody is not None and effective_db_backend.lower() != "postgres":
            raise ValueError("custody-bound hosted runtime requires PostgreSQL")
        if type(isolated_runtime_hosted) is not bool:
            raise TypeError("isolated_runtime_hosted must be a bool")
        if isolated_feature_data_dir is not None and (
            isolated_runtime_root is not None
            or isolated_runtime_namespace is not None
        ):
            raise ValueError(
                "isolated_feature_data_dir cannot be combined with the hosted "
                "isolated runtime root/namespace contract"
            )
        # PostgreSQL hosts commonly have no agent-local filesystem database.
        # Treat that construction shape as hosted even if its factory predates
        # the explicit runtime-scope arguments.  An isolated feature then fails
        # before startup instead of silently collapsing into agent_data/default.
        # A factory which knows its host-owned root and namespace can (and must)
        # supply them below to make the feature usable.
        self.isolated_runtime_hosted = bool(
            isolated_runtime_hosted
            or isolated_runtime_root is not None
            or isolated_runtime_namespace is not None
            or (
                storage_path is None
                and effective_db_backend.lower() == "postgres"
            )
        )
        self.isolated_runtime_root: Optional[Path] = None
        self.isolated_runtime_namespace: Optional[Path] = None
        self.isolated_runtime_path: Optional[Path] = None
        self.isolated_runtime_legacy_root: Optional[Path] = None
        self.isolated_runtime_scope = None
        if isolated_runtime_root is not None or isolated_runtime_namespace is not None:
            # Keep the hosted runtime boundary owned by the isolated-runtime
            # module. This validates path traversal once at construction and
            # the proxy reuses the same canonical scope when it launches a
            # feature, rather than deriving mutable placement from database
            # storage (which PostgreSQL-backed hosted agents deliberately lack).
            from kestrel_sovereign.features.isolated_runtime import (
                resolve_isolated_runtime_namespace,
                resolve_legacy_isolated_runtime_root,
            )

            runtime_scope = resolve_isolated_runtime_namespace(
                isolated_runtime_root, isolated_runtime_namespace
            )
            self.isolated_runtime_root = runtime_scope.root
            self.isolated_runtime_namespace = runtime_scope.namespace
            self.isolated_runtime_path = runtime_scope.path
            self.isolated_runtime_scope = runtime_scope
            if isolated_runtime_legacy_root is not None:
                self.isolated_runtime_legacy_root = (
                    resolve_legacy_isolated_runtime_root(
                        isolated_runtime_legacy_root,
                        runtime_scope,
                    )
                )
        elif isolated_runtime_legacy_root is not None:
            raise ValueError(
                "isolated_runtime_legacy_root requires the hosted isolated "
                "runtime root/namespace contract"
            )
        if (
            isolated_runtime_idle_timeout_seconds is not None
            or isolated_runtime_idle_timeouts is not None
            or isolated_runtime_telemetry_observer is not None
        ):
            from kestrel_sovereign.features.isolated_runtime import (
                configure_hosted_isolated_runtime_lifecycle,
            )

            if self.isolated_runtime_scope is None:
                raise ValueError(
                    "isolated runtime lifecycle policy requires an explicit hosted scope"
                )
            configure_hosted_isolated_runtime_lifecycle(
                self,
                idle_timeout_seconds=isolated_runtime_idle_timeout_seconds,
                idle_timeouts=isolated_runtime_idle_timeouts,
                telemetry_observer=isolated_runtime_telemetry_observer,
            )
        # Human display name for observability span attribution (#2602). Set to
        # a best-effort floor at construction so EVERY agent object carries the
        # attribute from birth — no construction path (fleet load, spawn /
        # inception, scheduler-context, single-agent host, CLI/REPL) can produce
        # an unnamed object whose LLM spans fall back to the emitter's
        # "unknown". ``initialize()`` (graph-node name) and
        # ``AgentManager._register_agent`` (registered routing key) override this
        # with progressively more authoritative names. Mirrored onto the owning
        # LLMService once it exists (below) so LLM-call spans are attributed from
        # the very first call (#2573).
        self.agent_name: str = self._derive_construction_display_name(
            did, storage_path
        )
        self._allowed_features = allowed_features
        self._restart_feature_profile_resolver = None
        self._sync_enabled = _resolve_sync_enabled(sync_enabled)
        # Optional injected payer-policy + host db for multi-tenant embedding
        # (#1649). When set, they override the standalone kestrel.toml /
        # on-disk host.db lookups during credential resolution at init.
        self._injected_payer_policy = payer_policy
        self._injected_host_db = host_db
        if hosted_telegram_route_attestation_resolver is not None:
            from kestrel_sovereign.features.isolated_runtime import (
                set_hosted_telegram_route_attestation_resolver,
            )

            set_hosted_telegram_route_attestation_resolver(
                self, hosted_telegram_route_attestation_resolver
            )
        # Scoped peer routing is an explicit dependency-injection seam for
        # hosted multi-tenant runtimes.  PeersFeature validates the pair at
        # initialization; keeping the opaque scope here avoids serializing it
        # into agent state or accepting any caller-controlled substitute.
        self.peer_directory_router = peer_directory_router
        self.peer_requester = peer_requester
        self.isolated_feature_data_dir = (
            Path(isolated_feature_data_dir).expanduser().resolve()
            if isolated_feature_data_dir is not None
            else None
        )
        self._sovereign_trust_root_path = sovereign_trust_root_path
        # Built at initialize, once the agent's DID is known (#4586).
        self.sender_identity_resolver = None
        self._constitution_source_descriptor_path = (
            constitution_source_descriptor_path
        )
        self.identity_export_dir = identity_export_dir

        # Per-agent constitution overlay (#898). When ``<agent_dir>/CONSTITUTION.md``
        # exists, its text becomes ``self.constitution_text`` so feature-side
        # grant lookups (e.g. ``ComputerUseFeature._granted_capabilities``)
        # see this agent's Amendment IX checkboxes instead of falling
        # through to the package constitution. Books I-II and the rest of
        # the framework continue to come from the package — only Amendment
        # IX grants are read from the overlay because that's what the
        # parser scopes to. Absent file → ``constitution_text`` stays None
        # and the package fallback is used (existing behavior).
        self.constitution_text: Optional[str] = None
        # sha256 of the overlay bytes as loaded, and whether that hash matches
        # the anchor stored in the agent's identity node. Until verified against
        # the anchor (in initialize()/audit), the overlay is treated as
        # UNTRUSTED — its Amendment IX capability grants are NOT honored (#1722).
        # This closes the self-grant: writing a CONSTITUTION.md next to the agent
        # DB no longer grants host shell, because an unanchored overlay's grants
        # are ignored and the integrity audit fails closed on it.
        self._constitution_overlay_path: Optional[Path] = None
        self._constitution_overlay_sha: Optional[str] = None
        self.constitution_overlay_verified: bool = False
        if storage_path:
            overlay = Path(storage_path).parent / "CONSTITUTION.md"
            self._constitution_overlay_path = overlay
            if overlay.exists():
                try:
                    overlay_bytes = overlay.read_bytes()
                    self.constitution_text = overlay_bytes.decode("utf-8")
                    self._constitution_overlay_sha = hashlib.sha256(
                        overlay_bytes
                    ).hexdigest()
                    logging.info(
                        "Loaded per-agent constitution overlay from %s "
                        "(sha256=%s, pending anchor verification)",
                        overlay, self._constitution_overlay_sha[:16],
                    )
                except OSError as exc:
                    logging.warning(
                        "Failed to read per-agent constitution overlay %s: %s",
                        overlay, exc,
                    )

        # Per-agent ``[privacy] computer_access`` opt-in (#956). The privacy
        # presets ship with ``computer_access=False`` by design — the design
        # comment in ``privacy.py`` says it "must be opted into explicitly
        # by setting the flag after preset construction." This is that
        # explicit path: read ``[privacy] computer_access`` from the agent's
        # ``kestrel.toml`` and apply it to the privacy_agent's PrivacyConfig
        # when it gets constructed in ``initialize()``. Default stays False.
        self._privacy_computer_access: bool = False
        # Inference remains opt-in per tenant. An enabled profile carries exact
        # ontology and rule versions; SleepMixin consumes this value on every
        # incremental maintenance pass and never selects a profile itself.
        # Managed agents receive this from their LocalAgentConfig; direct
        # agents retain the existing per-agent TOML control surface below.
        from kestrel_sovereign.knowledge.capabilities import (
            SemanticCapabilityConfigurationError,
            SemanticRuntimeCapabilities,
            semantic_capabilities_from_config,
        )
        from kestrel_sovereign.knowledge.inference import (
            InferenceError,
            InferenceLimits,
        )
        from kestrel_sovereign.knowledge.maintenance import (
            SemanticMaintenanceError,
            SemanticMaintenanceLimits,
            maintenance_allows_prior_verified_snapshot,
            maintenance_limits_from_config,
        )

        if semantic_inference_limits is not None and not isinstance(
            semantic_inference_limits, InferenceLimits
        ):
            raise RuntimeError("Invalid semantic inference limits")
        self.semantic_inference_profile = semantic_inference_profile
        self.semantic_inference_limits = semantic_inference_limits or InferenceLimits()
        if semantic_maintenance_limits is not None and not isinstance(
            semantic_maintenance_limits, SemanticMaintenanceLimits
        ):
            raise RuntimeError("Invalid semantic maintenance limits")
        self.semantic_maintenance_limits = (
            semantic_maintenance_limits or SemanticMaintenanceLimits()
        )
        if semantic_capabilities is not None and not isinstance(
            semantic_capabilities, SemanticRuntimeCapabilities
        ):
            raise RuntimeError("Invalid semantic capability selection")
        self.semantic_capabilities = (
            semantic_capabilities or SemanticRuntimeCapabilities.stable()
        )
        if semantic_capabilities is not None:
            try:
                self.semantic_capabilities.validate()
            except SemanticCapabilityConfigurationError as exc:
                raise RuntimeError("Invalid semantic capability selection") from exc
        self.semantic_inference_configured = semantic_inference_configured
        self.semantic_maintenance_configured = semantic_maintenance_configured
        # An explicitly injected runtime selection is itself an opt-in.  Do
        # not require direct constructors to also know the internal lifecycle
        # flag used by managed config/env boot paths.
        semantic_capabilities_configured = (
            semantic_capabilities_configured or semantic_capabilities is not None
        )
        self.semantic_capabilities_configured = semantic_capabilities_configured
        if type(semantic_maintenance_allow_prior_verified_snapshot) is not bool:
            raise RuntimeError(
                "Invalid semantic maintenance prior verified snapshot policy"
            )
        self.semantic_maintenance_allow_prior_verified_snapshot = (
            semantic_maintenance_allow_prior_verified_snapshot
        )
        if semantic_inference_profile is not None:
            from kestrel_sovereign.knowledge.inference import (
                validate_inference_profile,
            )

            try:
                validate_inference_profile(semantic_inference_profile)
            except InferenceError as exc:
                raise RuntimeError("Invalid semantic inference profile") from exc
        if not semantic_inference_configured:
            serialized_profile = os.environ.get(SEMANTIC_INFERENCE_CONFIG_ENV)
            if serialized_profile is not None:
                try:
                    environment_profile = json.loads(serialized_profile)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Invalid {SEMANTIC_INFERENCE_CONFIG_ENV} configuration"
                    ) from exc
                from kestrel_sovereign.knowledge.inference import (
                    inference_limits_from_config,
                    inference_profile_from_config,
                    validate_inference_profile,
                )

                try:
                    self.semantic_inference_profile = inference_profile_from_config(
                        environment_profile
                    )
                    self.semantic_inference_limits = inference_limits_from_config(
                        environment_profile
                    )
                    if self.semantic_inference_profile is not None:
                        validate_inference_profile(self.semantic_inference_profile)
                except InferenceError as exc:
                    raise RuntimeError(
                        f"Invalid {SEMANTIC_INFERENCE_CONFIG_ENV} configuration"
                    ) from exc
                semantic_inference_configured = True
                self.semantic_inference_configured = True
        serialized_capabilities = os.environ.get(SEMANTIC_CAPABILITIES_CONFIG_ENV)
        environment_capabilities_configured = os.environ.get(
            SEMANTIC_CAPABILITIES_CONFIGURED_ENV
        )
        if not semantic_capabilities_configured:
            if environment_capabilities_configured not in (None, "1"):
                raise RuntimeError(
                    f"Invalid {SEMANTIC_CAPABILITIES_CONFIGURED_ENV} configuration"
                )
            if (
                environment_capabilities_configured == "1"
                and serialized_capabilities is None
            ):
                raise RuntimeError(
                    f"{SEMANTIC_CAPABILITIES_CONFIGURED_ENV} requires "
                    f"{SEMANTIC_CAPABILITIES_CONFIG_ENV}"
                )
        if not semantic_capabilities_configured and serialized_capabilities is not None:
            try:
                capability_config = json.loads(serialized_capabilities)
                self.semantic_capabilities = semantic_capabilities_from_config(
                    capability_config
                )
            except (json.JSONDecodeError, SemanticCapabilityConfigurationError) as exc:
                raise RuntimeError(
                    f"Invalid {SEMANTIC_CAPABILITIES_CONFIG_ENV} configuration"
                ) from exc
            semantic_capabilities_configured = True
            self.semantic_capabilities_configured = True
        serialized_maintenance = os.environ.get(SEMANTIC_MAINTENANCE_CONFIG_ENV)
        environment_maintenance_configured = os.environ.get(
            SEMANTIC_MAINTENANCE_CONFIGURED_ENV
        )
        if not semantic_maintenance_configured:
            if environment_maintenance_configured not in (None, "1"):
                raise RuntimeError(
                    f"Invalid {SEMANTIC_MAINTENANCE_CONFIGURED_ENV} configuration"
                )
            if (
                environment_maintenance_configured == "1"
                and serialized_maintenance is None
            ):
                raise RuntimeError(
                    f"{SEMANTIC_MAINTENANCE_CONFIGURED_ENV} requires "
                    f"{SEMANTIC_MAINTENANCE_CONFIG_ENV}"
                )
        if not semantic_maintenance_configured and serialized_maintenance is not None:
            try:
                maintenance_config = json.loads(serialized_maintenance)
                self.semantic_maintenance_limits = maintenance_limits_from_config(
                    maintenance_config
                )
                self.semantic_maintenance_allow_prior_verified_snapshot = (
                    maintenance_allows_prior_verified_snapshot(
                        maintenance_config
                    )
                )
            except (json.JSONDecodeError, SemanticMaintenanceError) as exc:
                raise RuntimeError(
                    f"Invalid {SEMANTIC_MAINTENANCE_CONFIG_ENV} configuration"
                ) from exc
            semantic_maintenance_configured = True
            self.semantic_maintenance_configured = True
        if storage_path:
            agent_toml = Path(storage_path).parent / "kestrel.toml"
            if agent_toml.exists():
                try:
                    try:
                        import tomllib  # type: ignore[import-not-found]
                    except ImportError:
                        import tomli as tomllib  # type: ignore[import-not-found]
                    with open(agent_toml, "rb") as f:
                        toml_data = tomllib.load(f)
                except (OSError, ValueError) as exc:
                    logging.warning(
                        "Failed to read [privacy] or [semantic_inference] from %s: %s",
                        agent_toml, exc,
                    )
                else:
                    # Semantic inference is an explicit approval boundary, so
                    # parse it independently from optional privacy settings.
                    # A malformed [privacy] section cannot disable a valid
                    # materialization profile, and an invalid explicit profile
                    # always blocks startup.
                    if (
                        not semantic_inference_configured
                        and "semantic_inference" in toml_data
                    ):
                        from kestrel_sovereign.knowledge.inference import (
                            inference_limits_from_config,
                            inference_profile_from_config,
                            validate_inference_profile,
                        )

                        try:
                            self.semantic_inference_profile = (
                                inference_profile_from_config(
                                    toml_data["semantic_inference"]
                                )
                            )
                            self.semantic_inference_limits = (
                                inference_limits_from_config(
                                    toml_data["semantic_inference"]
                                )
                            )
                            if self.semantic_inference_profile is not None:
                                validate_inference_profile(
                                    self.semantic_inference_profile
                                )
                        except InferenceError as exc:
                            # Do not quietly disable a profile an operator
                            # explicitly placed in the agent configuration.
                            raise RuntimeError(
                                f"Invalid [semantic_inference] configuration in {agent_toml}"
                            ) from exc
                        semantic_inference_configured = True
                        self.semantic_inference_configured = True

                    if (
                        not semantic_maintenance_configured
                        and "semantic_maintenance" in toml_data
                    ):
                        try:
                            self.semantic_maintenance_limits = (
                                maintenance_limits_from_config(
                                    toml_data["semantic_maintenance"]
                                )
                            )
                            self.semantic_maintenance_allow_prior_verified_snapshot = (
                                maintenance_allows_prior_verified_snapshot(
                                    toml_data["semantic_maintenance"]
                                )
                            )
                        except SemanticMaintenanceError as exc:
                            raise RuntimeError(
                                f"Invalid [semantic_maintenance] configuration in {agent_toml}"
                            ) from exc
                        semantic_maintenance_configured = True
                        self.semantic_maintenance_configured = True

                    if (
                        not semantic_capabilities_configured
                        and "semantic_capabilities" in toml_data
                    ):
                        try:
                            self.semantic_capabilities = semantic_capabilities_from_config(
                                toml_data["semantic_capabilities"]
                            )
                        except SemanticCapabilityConfigurationError as exc:
                            raise RuntimeError(
                                f"Invalid [semantic_capabilities] configuration in {agent_toml}"
                            ) from exc
                        semantic_capabilities_configured = True
                        self.semantic_capabilities_configured = True

                    privacy = toml_data.get("privacy", {})
                    if not isinstance(privacy, Mapping):
                        logging.warning(
                            "Ignoring malformed [privacy] configuration in %s: expected a table",
                            agent_toml,
                        )
                    else:
                        self._privacy_computer_access = bool(
                            privacy.get("computer_access", False)
                        )

        # Hybrid-aware identity load (Quantum Hardening epic, Wave 3 follow-up).
        # Reads the legacy ECDSA key, the new hybrid keys (Ed25519 + ML-DSA-65),
        # and the succession statement if present. ``self.identity`` is the
        # ``AgentIdentity`` bundle; ``self.identity.is_hybrid`` is True for
        # post-ceremony agents.
        #
        # ``self._private_key`` is set to the legacy ECDSA private key for
        # backward compatibility with code that grabs it via getattr (most
        # notably ``multi_agent.agent_manager.spawn_agent`` — pre-ceremony agents
        # were silently broken there because nothing was setting this).
        #
        # Construction before inception writes identity material is valid.
        # Once any identity artifact exists, however, loading is a readiness
        # gate: custody, completeness, cryptographic binding, and DID binding
        # failures must never downgrade the running agent to ``identity=None``.
        self.identity = None
        self._private_key = None
        if self.storage_path and self.did:
            storage_dir = Path(self.storage_path).parent
            legacy_docs = (
                sorted(storage_dir.glob("kestrel_0x*.json"))
                if storage_dir.is_dir()
                else []
            )
            born_hybrid_docs = (
                sorted(storage_dir.glob("*_did.json"))
                if storage_dir.is_dir()
                else []
            )
            identity_artifacts_present = bool(
                legacy_docs
                or born_hybrid_docs
                or (
                    storage_dir.is_dir()
                    and (
                        any(storage_dir.glob("kestrel_0x*.key.enc"))
                        or any(storage_dir.glob("kestrel_0x*.pem"))
                        or any(storage_dir.glob("*_ed25519.key.enc"))
                        or any(storage_dir.glob("*_mldsa65.bytes.enc"))
                        or any(storage_dir.glob("*_archival_slhdsa*.bytes.enc"))
                        or any((storage_dir / "successions").glob("*.json"))
                    )
                )
            )
            if identity_artifacts_present:
                from kestrel_sovereign.identity.runtime_identity import (
                    IdentityReadinessError,
                    load_agent_identity,
                )

                if not legacy_docs and not born_hybrid_docs:
                    raise IdentityReadinessError(
                        "integrity",
                        cause_type="IdentityDocumentMissing",
                    )
                if (
                    len(legacy_docs) > 1
                    or len(born_hybrid_docs) > 1
                    or (legacy_docs and born_hybrid_docs)
                ):
                    raise IdentityReadinessError(
                        "integrity",
                        cause_type="AmbiguousIdentityDocuments",
                    )

                legacy_key_id = legacy_docs[0].stem if legacy_docs else None
                try:
                    loaded = load_agent_identity(
                        legacy_key_id,
                        storage_dir=storage_dir,
                    )
                    bound_dids = {
                        candidate
                        for candidate in (loaded.legacy_did, loaded.new_did)
                        if candidate
                    }
                    if self.did not in bound_dids:
                        raise IdentityReadinessError(
                            "binding",
                            cause_type="ConfiguredDIDMismatch",
                        )

                    self.identity = loaded
                    # Born-hybrid agents have no legacy keypair;
                    # consumers of _private_key (e.g. wallet plumbing
                    # in spawn) get None and already guard for it.
                    if self.identity.legacy_keypair is not None:
                        self._private_key = self.identity.legacy_keypair.private_key
                    if self.identity.is_born_hybrid:
                        logging.info(
                            "Agent identity loaded as BORN-HYBRID: %s",
                            self.identity.new_did,
                        )
                    elif self.identity.is_hybrid:
                        logging.info(
                            "Agent identity loaded as HYBRID: legacy=%s -> new=%s",
                            self.identity.legacy_did, self.identity.new_did,
                        )
                    else:
                        logging.info(
                            "Agent identity loaded as legacy-only: %s",
                            self.identity.legacy_did,
                        )
                except IdentityReadinessError:
                    raise
                except Exception as exc:
                    # Do not chain the detailed loader exception: it can carry
                    # filesystem paths or secret-bearing crypto/provider text,
                    # and generic startup traceback logging must remain safe.
                    raise IdentityReadinessError.from_load_error(exc) from None

        # Determine database backend
        self._db_backend = effective_db_backend
        self._shared_postgres_advisory_backend = (
            shared_postgres_advisory_backend
        )
        # Birth-record capability the runtime database could not be given and
        # no retry can supply (#2871). Surfaced by the ``birth_record`` health
        # check; empty on every healthy agent.
        self._birth_record_shortfall: List[str] = []
        self._birth_record_shortfall_retryable = False
        self._database_url = database_url or os.environ.get("KESTREL_DATABASE_URL")
        # ``_database_url`` is deliberately the resolved storage setting, but
        # a shared pool has an independent advisory-lock pool.  Preserve the
        # constructor provenance so an ambient URL cannot discard a custom
        # connector, SSL context, or other connection recipe copied from that
        # pool.  A non-empty explicit ``database_url`` remains the backwards-
        # compatible override for callers that intentionally configure the
        # scheduler pool independently.
        self._explicit_advisory_dsn = database_url or None

        # Storage will be initialized asynchronously.
        #
        # PRIVACY BOUNDARY (#2672). ``self.storage`` is the privacy-governing
        # boundary — its graph writes default-deny user-derived content in
        # volatile modes. ``self._raw_storage`` is the UNGOVERNED store beneath
        # it: a privileged, first-party control-plane handle used by core paths
        # that must persist regardless of conversational privacy mode (identity
        # node, constitution/doctrine anchors), each of which carries its own
        # explicit volatile-mode gate. It is deliberately NOT part of the
        # feature-facing storage API; in-tree/entry-point features are first-party
        # code sharing this interpreter (they can already reach anything), so the
        # privacy wrapper is a governed API surface for the SANCTIONED path
        # (persist via ``self.agent.storage``), NOT an in-process sandbox. The
        # hard boundary against untrusted extension code is process isolation
        # (``features/isolated_runtime.py``), which never receives this object.
        self._raw_storage = None
        self.storage = None
        self.tool_effect_store = None
        # Set only from the durable spawned_by edge during initialize().
        # AgentManager consumes this private projection when rebuilding its
        # runtime authority indexes; it must never trust an arbitrary in-memory
        # ``spawn_mandate`` supplied by a caller for that purpose.
        self._persisted_spawn_mandate = None

        # Explicit boot state (#2522). Replaces the old ``_raw_storage is None``
        # proxy that let a second initialize() skip the body and run only the
        # readiness tail over partial state. The boot sequence advances this
        # NOT_STARTED → IN_PROGRESS → READY, or → FAILED (terminal, rolled back)
        # on any phase failure. Readiness may only fire in READY.
        self._boot_state: BootPhaseState = BootPhaseState.NOT_STARTED
        self._boot_context: Optional[BootContext] = None
        # The ``post_all_features_loaded`` lifecycle barrier: True only once
        # every discovered feature finished cross-feature wiring. Work that
        # resolves other features' tools (the scheduler, #2474) must not run
        # before it, or an owner that loads later looks permanently absent.
        self._post_all_features_loaded_complete = False
        # AgentManager installs this private hosted-boot boundary before
        # initialize().  It runs immediately after storage is available and
        # before providers, signals, or features can acquire active authority.
        # Standalone/direct boots have no host authority to validate.
        self._host_authority_preflight = None
        self._host_authority_boot_deadline_handle: Optional[
            asyncio.TimerHandle
        ] = None
        self._host_authority_boot_expired = False

        self._llm_service_needs_native_usage = (
            llm_service is None and self._execution_custody is not None
        )
        self.llm_service = llm_service or LLMService()
        from kestrel_sovereign.agent.operator_signals import OperatorSignalProducer
        self.operator_signal_producer = OperatorSignalProducer(self)
        # Claim this LLMService for this agent. If an externally-provided
        # llm_service was already claimed by another agent (the adversarial-
        # test sharing pattern), this raises LLMServiceAlreadyAttachedError
        # so the cross-agent state-leak invariant is enforced at construction
        # time. See LLMService.attach_to_agent for the rationale.
        #
        # Guarded by hasattr because some tests inject lightweight LLM fakes
        # (MockLLMService et al.) that only implement the generate/model
        # surface. Real LLMService instances always have attach_to_agent;
        # the invariant is enforced for them and silently waived for fakes.
        if hasattr(self.llm_service, "attach_to_agent"):
            # Resolve the canonical type independently of the replaceable
            # construction factory (hosts/tests may supply a callable there).
            from kestrel_sovereign.llm.service import LLMService as NativeLLMService

            if isinstance(self.llm_service, NativeLLMService):
                self.llm_service.attach_to_agent(did, execution_custody=self._execution_custody)
                # AgentManager supplies a service before native storage exists.
                # It needs the same original-session usage executor as a
                # directly constructed service, not a later SQLAlchemy pool.
                self._llm_service_needs_native_usage = bool(
                    self._execution_custody is not None
                    and self.llm_service._usage_db is None
                )
            else:
                self.llm_service.attach_to_agent(did)
        # Mirror the construction-time display name onto the LLMService so LLM
        # spans are attributed from the very first call — including the genesis
        # audit and feature-init calls that run inside initialize() before the
        # registrar's authoritative stamp lands (#2602 / #2573).
        self._set_display_name(self.agent_name)
        # #1563: give every stateful adapter (currently just
        # CodexAdapter) a reference to this agent so the failure-
        # result rewrite can cross-reference the SecurityFeature's
        # audit log when classifying a tool failure. Without this,
        # the audit slot defaults to empty and audit-backed
        # USER_DENIED gets misclassified as SANDBOX_BLOCKED from
        # the raw "rejected by user" pattern alone. Best-effort:
        # adapters that don't expose ``attach_agent_for_audit``
        # (legacy / external) are silently skipped. An adapter whose attach
        # RAISES is a different condition: it may have torn down its
        # approval bridge before binding the audit reference, so the
        # failure-result rewrite runs without its cross-check for the rest
        # of the process. That is logged at WARNING, the level this module
        # gives every other best-effort failure, so it is visible under the
        # default INFO configuration. This branch used to log through a
        # ``logger`` name the module never binds, so the first raising
        # adapter turned into a NameError out of __init__ and the agent
        # never constructed (#3261).
        for provider in getattr(self.llm_service, "providers", []):
            adapter = provider.get("adapter")
            if adapter is not None and hasattr(adapter, "attach_agent_for_audit"):
                try:
                    adapter.attach_agent_for_audit(self)
                except Exception as exc:  # noqa: BLE001
                    logging.getLogger(__name__).warning(
                        "attach_agent_for_audit failed on %s: %s",
                        type(adapter).__name__, exc,
                    )
        self.pg_pool = pg_pool
        # Note: agent_id is a @property that returns self.did (see below).
        # Do NOT set self.agent_id = ... here; it would shadow the property.
        self.privacy_agent = None  # Will be initialized after storage
        self.lighthouse_provider = None  # Will be initialized after storage if API key available
        # Why boot could not build the Lighthouse provider, when it tried and
        # failed; the agent's health check reports it (#2874).
        self.lighthouse_provider_error: Optional[str] = None
        self.wallet = None  # Set by WalletFeature.initialize()
        self.sleep_hooks = []  # *SleepHook instances; features append in post_all_features_loaded()
        # Declarative SDK contributions are wired lazily once the existing
        # per-agent wait/signal registries exist.  The operator registry is the
        # single service/workflow registry for this agent lifecycle.
        from kestrel_sovereign.operator import OperatorRuntimeRegistry

        self.operator_registry = OperatorRuntimeRegistry()
        self.feature_contribution_runtime = None
        self.permission_defaults_registry = None
        self.setup_step_registry = None
        self.context_clause_registry = None
        from kestrel_sovereign.operator.host_services import HostServiceBinding
        self._host_services = HostServiceBinding(self, host_service_resolver)
        self._host_context_clause_registry = host_context_clause_registry
        # Bootstrap service is constructed in initialize(); default it here so
        # any code path that runs before/without full initialization (e.g. a
        # COGNITION signal dispatch reaching process_input's bootstrap check)
        # sees None instead of raising AttributeError (#1632).
        self.bootstrap_service: Optional[BootstrapService] = None
        # Context manager is likewise constructed in initialize(). Default it
        # here so a COGNITION signal dispatch (e.g. the restart.completed wake)
        # reaching process_input before initialize() finishes sees None and
        # defers for retry, instead of crashing the turn with an opaque
        # AttributeError on a half-built agent. Same race class as #1632; the
        # restart wake is the path that surfaced it (#1796/#1797).
        self.context_manager: Optional[ContextManager] = None
        # The session id of the in-flight turn, set under the turn lock by
        # process_input / the streaming turn and cleared on turn exit. Tools
        # that must scope to the active conversation read it (read_attachment;
        # request_restart's origin-session capture, #1809). None = no turn.
        self._active_session_id: Optional[str] = None
        # The turn id that currently HOLDS the turn lock, set/cleared by
        # `_turn_lifecycle`. Pairs with the task-local `_BOUND_TURN_SESSION`
        # binding the lifecycle publishes, so a caller can tell "I belong to
        # the live turn" from "my task inherited a finished turn's context" —
        # the check that keeps a detached task from reading a concurrent
        # turn's `_active_session_id` (#2877). The raw `_CURRENT_TURN_ID` is
        # attribution only and is not consulted (#3114). Read via
        # `get_turn_bound_session_id`, not directly.
        self._live_turn_id: Optional[str] = None
        # Concrete owner of the live CONVERSATION span.  ContextVars are copied
        # into detached children, so task identity is required when deciding
        # whether a privacy transition may re-enter from inside the turn.
        self._live_turn_task: Optional[asyncio.Task] = None

        # TaskManager for A2A unified routing
        self.task_manager: Optional[TaskManager] = None

        # Features will be initialized after storage
        self.features: Dict[str, Feature] = {}
        self.rejected_feature_contributions = ()

        # Hooks manager for security and middleware
        self.hooks_manager = HooksManager()

        # Cached features prompt (built once at session start)
        self._cached_features_prompt: str = ""

        # Event listeners for SSE notifications
        self._event_listeners: List[Any] = []

        # Events emitted while no SSE listener is connected are buffered
        # here and replayed to the first listener that connects. Covers the
        # host-startup gap: feature.initialize() can emit_event (e.g. the
        # restart `completed` status — #1551) before the browser reconnects
        # its notifications stream. Bounded in EventManagerMixin.
        self._pending_events: List[Any] = []

        # Pending task completion notifications (for background tasks)
        self._pending_task_notifications: List[str] = []
        self._background_tasks: set[asyncio.Task] = set()
        # Server-owned agents transfer the ready-phase publication boundary to
        # their host before ``initialize()``.  This is deliberately separate
        # from the host-context gate: a dynamically loaded agent can begin
        # initialization after that one-time startup gate is already open, but
        # must still wait until the manager publishes and onboards it.
        self._agent_readiness_host_owned = False
        self._agent_ready_hooks_deferred = False
        self._agent_ready_hooks_completed = False
        # If the bounded durable tail cannot wait for dispatcher release, this
        # task owns the only safe successor: dispatcher drain followed by the
        # matching storage close.  It deliberately does not live in
        # ``_background_tasks`` because that set is cancelled at the start of
        # the tail; cancelling it would revive the post-close durable-write
        # race the continuation exists to prevent.
        self._durable_shutdown_continuation: Optional[asyncio.Task] = None
        self._durable_shutdown_continuation_lock = asyncio.Lock()
        self._durable_shutdown_tail_tasks: set[asyncio.Task] = set()
        # Whether any shutdown so far, or a tail step one retained, left the
        # durable cleanup degraded. Every later shutdown reports it (#4000).
        self._durable_cleanup_degraded = False
        # How each retained tail step that ended in a close overrun was
        # classified, once: True when recorded as degraded cleanup, False when
        # it is raised. Every observer of that step gets the same result.
        self._retained_tail_close_overruns: "weakref.WeakKeyDictionary[asyncio.Task, bool]" = (
            weakref.WeakKeyDictionary()
        )

        # Cancellation tracking for stop button functionality
        self._current_request_id: Optional[str] = None
        self._active_request_ids: set[str] = set()
        # A caller may retry the same id while its original delivery is still
        # running. The request-level maps are compatibility projections; the
        # generation index keeps each top-level delivery independently owned
        # while nested registrations reference-count that exact generation.
        self._active_request_counts: dict[str, int] = {}
        self._active_request_generations: dict[str, int] = {}
        self._active_request_generation_counts: dict[tuple[str, int], int] = {}
        self._next_request_generation = 0
        self._abandoned_request_generations: dict[str, set[int]] = {}
        self._abandoned_request_dispositions: dict[
            tuple[str, int], RequestCompletionDisposition
        ] = {}
        # Monotonic registration time per active request id so the
        # restart coordinator can age out stale markers (#1558).
        self._active_request_started_at: dict[str, float] = {}
        self._active_request_generation_started_at: dict[
            tuple[str, int], float
        ] = {}
        # Observable turn IDs resolve to the task-local invocation/request IDs
        # that the cooperative Stop loop already understands (#3141).
        self._turn_request_ids: dict[str, str] = {}
        # Feature-owned turn roots told how each turn ended (#3159); see
        # ``TurnLifecycleMixin.add_turn_outcome_listener`` for the contract.
        self._turn_outcome_listeners: list = []
        self._cancelled_requests: set = set()
        self._cancelled_request_generations: set[tuple[str, int]] = set()
        # An exact Stop can race ahead of the matching HTTP request's lifecycle
        # registration. The short-lived entry is consumed by that first
        # generation so an acknowledged Stop cannot be followed by late work.
        self._pending_request_cancellations: dict[str, float] = {}
        # Stop is acknowledged only after endpoint cleanup has observed the
        # request leave execution. RequestLifecycleMixin owns these waiters.
        self._request_completion_events: dict[
            tuple[str, int], asyncio.Future[object]
        ] = {}
        # Task-reentrant so a durable-identity write (rename / description /
        # discovery / user-name / SOUL) invoked as a TOOL inside a streamed turn
        # — which already holds this lock across the whole turn — re-enters
        # instead of self-deadlocking on its own task's lock (#2672 review P1).
        self._privacy_transition_lock = ReentrantTransitionLock()
        # Serializes durable signal persistence against a privacy transition
        # without the privacy-transition lock every turn holds (#3316).
        self._durable_persistence_gate = DurablePersistenceGate()
        # Names the privacy policy each durable signal is committed under, for
        # its ingress trust receipt (#3484). The instance nonce keeps epochs
        # from two runs of one agent distinct; the counter advances each time
        # a transition installs a mode.
        self._privacy_policy_instance = uuid4().hex
        self._privacy_policy_epoch = 0
        # A data-destructive privacy transition (e.g. PUBLIC → EPHEMERAL) staged
        # awaiting explicit confirmation via confirm_privacy_transition. None when
        # no transition is pending. Guarded by _privacy_transition_lock.
        self._pending_privacy_transition: Optional[PrivacyMode] = None
        # The model mandate a local-only privacy mode displaced, restored when
        # the agent leaves it. Recorded with the mode (#3554); see
        # ``kestrel_sovereign.agent.privacy_state``.
        self._privacy_saved_preference: Optional[SavedModelPreference] = None
        # True when boot could not read the privacy record at all: nothing is
        # written over it until a transition can read it.
        self._privacy_record_unread = False

        # Shared lock manager for the dispatcher (Phase 1) AND the turn
        # lifecycle (Phase 2). CONVERSATION is acquired by `_turn_lifecycle`
        # in `process_input`/`process_input_streaming` — registered signal
        # sources are forbidden from declaring it (registry enforces).
        self._lock_manager = OrderedLockManager()
        # Serializes constitutional deadline increments/audits. The durable
        # store itself is initialized after the primary DB connects.
        self._constitution_state_lock = asyncio.Lock()
        self._constitution_state_lock_owner = None
        self._constitution_state_store = None

        # Session state
        self._session_briefed = False
        self._safe_mode = False

        # Dynamic tool loading: explored features get direct tool access
        self._explored_features: dict = {}  # ordered dict (insertion order) for LRU eviction
        self._direct_tools: dict = {}
        self._direct_tool_defs: list = []
        self._tool_to_feature: dict = {}  # tool_name -> feature tool_name
        # #2935: bumped by every change to the direct-tool registry or the
        # loaded feature map, and stamped on each derived tool allowlist, so a
        # refusal can say which registry produced the set it was checked
        # against. The per-turn ledger behind "accepted earlier this turn"
        # lives in kestrel_sovereign.agent.tool_allowlist.
        self._tool_registry_generation: int = 0
        self._constitution_receipt_tool_calls: list[dict] = []
        self._constitution_receipt_expected: Optional[dict] = None
        # #1580 (D): pinned features are exempt from LRU eviction.
        # Populated by `_promote_startup_feature_tools` for every
        # feature whose `promote_tools_on_startup = True` (Peers /
        # Tasks / Spawn today, plus #1578 / B's Save and Strategy
        # additions). Without a pin tier, a long session that
        # explores many features could silently evict operationally
        # critical tools (get_peer_task_result, save_item, etc.).
        self._pinned_features: set = set()

        # Initialize constitution audit tracking
        self._init_constitution_audit_tracking()

    @staticmethod
    def _derive_construction_display_name(
        did: str, storage_path: Optional[str]
    ) -> str:
        """Best-effort human display name known at construction time (#2602).

        The authoritative name is resolved later — the agent's graph node in
        ``initialize()`` and the registered routing key in
        ``AgentManager._register_agent`` — so this is only the construction-time
        floor: an agent that emits a span before either runs is still attributed
        to a real name rather than the observability emitter's "unknown"
        fallback. Resolution order: the agent directory's ``[agent] name`` from
        ``kestrel.toml`` (the config name), then the data-directory name, then a
        DID label as a last resort. Never returns an empty string.
        """
        if storage_path:
            agent_dir = Path(storage_path).parent
            toml_path = agent_dir / "kestrel.toml"
            if toml_path.exists():
                try:
                    try:
                        import tomllib  # type: ignore[import-not-found]
                    except ImportError:
                        import tomli as tomllib  # type: ignore[import-not-found]
                    with open(toml_path, "rb") as f:
                        configured = tomllib.load(f).get("agent", {}).get("name")
                    if configured:
                        return str(configured)
                except Exception:  # noqa: BLE001 - best-effort floor only
                    logging.debug(
                        "Failed to read [agent] name from %s", toml_path,
                        exc_info=True,
                    )
            dir_name = agent_dir.name
            if dir_name and dir_name not in (".", "..", "/"):
                return dir_name
        return did or "Unnamed Agent"

    def _set_display_name(self, name: Optional[str]) -> None:
        """Publish the human display name used for observability attribution.

        Sets ``self.agent_name`` — the plain instance attribute the
        observability emitter reads — and mirrors it onto the owning
        ``LLMService`` so LLM-call spans carry ``kestrel.agent_name`` (#2573)
        instead of the emitter's "unknown" fallback (#2602). Called at three
        points, each overriding the last: ``__init__`` (construction-time floor
        from config / data-dir), ``initialize()`` (authoritative name from the
        agent's graph node), and ``AgentManager._register_agent`` (the
        registered routing key). A falsy ``name`` is ignored so a later, less
        specific resolution never blanks out an already-good name.
        """
        if not name:
            return
        self.agent_name = name
        llm = getattr(self, "llm_service", None)
        if llm is not None and hasattr(llm, "set_agent_display_name"):
            try:
                llm.set_agent_display_name(name)
            except Exception:  # noqa: BLE001 - attribution must never break init
                logging.debug(
                    "Failed to mirror agent display name to LLMService",
                    exc_info=True,
                )

    def register_constitution_receipt_tool(
        self, *, canary: str, signal_id: str
    ) -> None:
        """Expose the per-turn phantom constitution receipt tool.

        The dispatcher calls this only for claude_code COGNITION
        dispatches with require_constitution_echo=True. The tool is
        removed by clear_constitution_receipt_tool after verification,
        so it never becomes a durable user-facing capability.
        """
        from kestrel_sovereign.signals.constitution_canary import (
            PHANTOM_RECEIPT_ARG_NAME,
            PHANTOM_RECEIPT_TOOL_NAME,
        )

        self._constitution_receipt_tool_calls = []
        self._constitution_receipt_expected = {
            "canary": canary,
            "signal_id": signal_id,
        }
        self._direct_tools[PHANTOM_RECEIPT_TOOL_NAME] = None
        self._tool_to_feature[PHANTOM_RECEIPT_TOOL_NAME] = (
            PHANTOM_RECEIPT_TOOL_NAME
        )
        self._direct_tool_defs = [
            tool_def for tool_def in self._direct_tool_defs
            if tool_def.get("function", {}).get("name")
            != PHANTOM_RECEIPT_TOOL_NAME
        ]
        bump_registry_generation(self)
        self._direct_tool_defs.append(
            {
                "type": "function",
                "function": {
                    "name": PHANTOM_RECEIPT_TOOL_NAME,
                    "description": (
                        "Confirm receipt of the current turn's "
                        "constitutional system prompt. Operational "
                        "metadata only; produces no user-visible work."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            PHANTOM_RECEIPT_ARG_NAME: {
                                "type": "string",
                                "description": (
                                    "The exact constitution receipt "
                                    "canary supplied in the system prompt."
                                ),
                            }
                        },
                        "required": [PHANTOM_RECEIPT_ARG_NAME],
                        "additionalProperties": False,
                    },
                },
            }
        )

    def clear_constitution_receipt_tool(self) -> None:
        """Remove the per-turn phantom receipt tool from the tool catalog."""
        from kestrel_sovereign.signals.constitution_canary import (
            PHANTOM_RECEIPT_TOOL_NAME,
        )

        self._direct_tools.pop(PHANTOM_RECEIPT_TOOL_NAME, None)
        self._tool_to_feature.pop(PHANTOM_RECEIPT_TOOL_NAME, None)
        self._direct_tool_defs = [
            tool_def for tool_def in self._direct_tool_defs
            if tool_def.get("function", {}).get("name")
            != PHANTOM_RECEIPT_TOOL_NAME
        ]
        bump_registry_generation(self)
        self._constitution_receipt_tool_calls = []
        self._constitution_receipt_expected = None

    async def _handle_constitution_receipt_tool(
        self, *, canary: str = ""
    ) -> dict:
        """No-op handler for the phantom constitution receipt tool."""
        from kestrel_sovereign.signals.constitution_canary import (
            PHANTOM_RECEIPT_ARG_NAME,
            PHANTOM_RECEIPT_TOOL_NAME,
        )

        self._constitution_receipt_tool_calls.append(
            {
                "name": PHANTOM_RECEIPT_TOOL_NAME,
                "arguments": {PHANTOM_RECEIPT_ARG_NAME: canary},
            }
        )
        expected = self._constitution_receipt_expected or {}
        return {
            "success": True,
            "recorded": canary == expected.get("canary"),
        }

    @staticmethod
    def _derive_legacy_key_id(did: str) -> Optional[str]:
        """Derive ``kestrel_<eth_address>`` from a ``did:pkh:eip155:1:0x…`` DID.

        Returns ``None`` for DID methods we can't map to a legacy key
        file (e.g. did:web on a fresh-minted hybrid agent that has no
        legacy material). Callers handle the None case.
        """
        if did.startswith("did:pkh:eip155:1:"):
            return f"kestrel_{did[len('did:pkh:eip155:1:'):]}"
        return None

    @property
    def is_hybrid(self) -> bool:
        """True iff a succession statement was loaded at construction."""
        return self.identity is not None and self.identity.is_hybrid

    @property
    def signing_did(self) -> str:
        """The DID the agent should sign new artifacts AS.

        - Hybrid agent: the new ``did:web`` URI from the succession.
        - Legacy or pre-inception agent: the constructor's ``did`` arg.

        Existing code that uses ``agent.did`` keeps working — that
        attribute is unchanged. Code that wants the post-rotation
        identity reads ``agent.signing_did``.
        """
        if self.is_hybrid:
            return self.identity.new_did
        return self.did

    @property
    def agent_id(self) -> str:
        """Derived identity alias — always returns self.did.

        DID is the canonical identity for every Kestrel agent.  ``agent_id``
        exists as a convenience alias so that storage layers and feature
        packages that accept an ``agent_id`` parameter receive the DID
        without callers having to translate.

        See: https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/500
        """
        return self.did

    def get_feature(self, name: str):
        """Look up a registered feature by class name, tool_name, or a
        case-insensitive shorthand.

        Features are stored in ``self.features`` keyed by
        ``Feature.name`` (which is ``__class__.__name__``), so
        ``"SecurityFeature"`` is the canonical key. Six call sites
        historically passed the lowercase shorthand (``"security"``)
        and missed.

        Resolution, all case-insensitive:

        1. Exact dict lookup on ``name``.
        2. Class-name match — also accepts the ``"Feature"`` suffix
           being absent (so ``"security"`` → ``SecurityFeature``).
        3. ``tool_name`` match — same suffix tolerance for the
           auto-derived ``"_feature"`` (so ``"security"`` →
           ``security_feature``).

        ``Feature.tool_name`` is a property, so accessing it on a
        feature whose subclass overrides it as a non-property still
        works.
        """
        if not name:
            return None
        feature = self.features.get(name)
        if feature is not None:
            return feature

        target = name.lower()
        target_with_suffix = (
            target if target.endswith("feature") else target + "feature"
        )

        for feat in self.features.values():
            class_name = feat.name.lower() if getattr(feat, "name", None) else ""
            if class_name in (target, target_with_suffix):
                return feat
            try:
                tool_name = (getattr(feat, "tool_name", "") or "").lower()
            except Exception:
                tool_name = ""
            target_tool = (
                target if target.endswith("_feature") else target + "_feature"
            )
            if tool_name and tool_name in (target, target_tool):
                return feat
        return None

    @property
    def mcp_agent(self):
        """Lazy lookup for MCPAgent feature."""
        return self.features.get("MCPAgent")

    @property
    def model_agent(self):
        """Lazy lookup for ModelAgent feature."""
        return self.features.get("ModelAgent")

    @property
    def is_demo(self) -> bool:
        """True when this agent was inceptioned with ``is_demo=True`` (#766).

        Demo-scoped agents bypass the destructive-op guardrails the server
        applies to live agents — the multi_agent operator opted in to letting
        demos clear history, toggle permissions, and switch privacy modes
        without an explicit authorization header.
        """
        return getattr(self, "_is_demo", False)

    @property
    def is_test_instance(self) -> bool:
        """True when this agent was inceptioned with ``is_test_instance=True``."""
        return getattr(self, "_is_test_instance", False)

    def _resolve_payer_policy(self):
        """The PayerPolicy for credential resolution at init.

        Prefers an injected policy (multi-tenant embedding, #1649); otherwise
        loads from the standalone ``kestrel.toml`` ``[payments]`` section.
        """
        if self._injected_payer_policy is not None:
            return self._injected_payer_policy
        from kestrel_sovereign.services.payer_resolver import load_policy_from_toml
        return load_policy_from_toml()

    async def _resolve_host_db(self, *, required=True):
        """The host-level AsyncDatabase holding HostKeyStorage masters.

        Prefers an injected host db (multi-tenant embedding, #1649); otherwise
        opens the on-disk SQLite ``host.db`` next to this agent's storage.
        Returns None when neither is available (resolver then falls back to the
        agent's own db, which has no host_service_keys rows).
        """
        if self._injected_host_db is not None:
            return self._injected_host_db
        if not required:
            return None
        existing = vars(self).get("_resolved_local_host_db")
        if existing is not None:
            return existing
        from kestrel_sovereign.services.payer_resolver import open_host_db
        from kestrel_sovereign.storage.async_database import (
            DatabaseInitializationCleanupError,
        )
        try:
            db = await open_host_db(storage_path=self.storage_path)
        except DatabaseInitializationCleanupError as error:
            # The factory could not prove native retirement. Adopt its actual
            # database before rollback can yield or forget the birth result.
            db = error.retirement_owner
            if db is not None:
                self._resolved_local_host_db = db
                self._resource_custody().acquire("host_key_database")
                ctx = vars(self).get("_boot_context")
                if ctx is not None:
                    ctx.on_rollback("host_key_database", self._close_local_host_db)
            self._remember_shutdown_control(error)
            raise
        if db is not None:
            self._resolved_local_host_db = db
            self._resource_custody().acquire("host_key_database")
            ctx = vars(self).get("_boot_context")
            if ctx is not None:
                ctx.on_rollback("host_key_database", self._close_local_host_db)
        return db

    async def _close_local_host_db(self):
        from kestrel_sovereign.storage.async_database import _close_owned_database

        db = vars(self).get("_resolved_local_host_db")
        if db is not None:
            await _close_owned_database(db)
            self._resolved_local_host_db = None
        return ReleaseOutcome.RELEASED

    async def _payer_host_db(self, spec):
        from kestrel_sdk.payer_policy import PayerKind

        return await self._resolve_host_db(required=spec.kind in {
            PayerKind.HOST_MASTER_PROVISIONED,
            PayerKind.USER_MASTER_PROVISIONED,
            PayerKind.SPONSOR,
        })

    async def _load_or_promote_soul_resource(
        self, agent_data_dir: Optional[str]
    ) -> None:
        """Prefer canonical encrypted SOUL, else promote a disk seed/cache.

        Serving canonical over a SOUL.md that differs from it is reported, not
        done silently (#3779): the file's edits are not in effect until the
        Sovereign makes the file canonical with ``!revise-soul``.
        """
        try:
            loaded = await self.context_builder.load_canonical_soul_resource()
        except Exception as exc:
            if is_execution_control_error(exc):
                raise
            logging.warning("Canonical SOUL resource load failed: %s", exc)
            loaded = False
        if loaded:
            drift = (await inspect_soul_file(self.storage, agent_data_dir)).boot_warning()
            if drift:
                logging.warning("SOUL file drift for %s: %s", self.agent_id, drift)
            return

        if not agent_data_dir:
            return
        soul_path = Path(agent_data_dir) / "SOUL.md"
        if not soul_path.exists():
            return
        try:
            content = soul_path.read_text(encoding="utf-8")
        except Exception as exc:
            logging.warning("SOUL.md seed read failed during promotion: %s", exc)
            return
        if not content.strip():
            return
        # Privacy boundary (#2672 review P1): promoting a disk SOUL seed writes the
        # user-derived body into the encrypted resource table AND a durable graph
        # reference. In a volatile privacy mode, skip the promotion and load the
        # seed in-session only — nothing durable is created.
        from kestrel_sovereign.features.storage_access import (
            hides_persisted_user_content,
        )
        if hides_persisted_user_content(self):
            logging.info(
                "SOUL.md seed not promoted — durable identity-resource writes are "
                "disabled in the current privacy mode; loading it in-session only "
                "(#2672)"
            )
            try:
                self.context_builder._load_soul_md()
            except Exception as exc:
                logging.warning("In-session SOUL.md seed load failed: %s", exc)
            return
        try:
            await self.storage.promote_soul_seed(
                content,
                created_by=self.agent_id,
                source=str(soul_path),
            )
            await self.context_builder.load_canonical_soul_resource()
            logging.info("Promoted SOUL.md seed into canonical private resource")
        except Exception as exc:
            if is_execution_control_error(exc):
                raise
            logging.warning("SOUL.md seed promotion failed: %s", exc)

    async def _maybe_refresh_user_byok_resolver(self, user_passphrase: str | None) -> None:
        """Re-resolve LLM provider if using USER_BYOK and passphrase is provided.

        USER_BYOK agents require a per-request passphrase to decrypt their provider
        credentials. This method re-resolves the LLM key resolver with the fresh
        passphrase for each request. Non-BYOK agents and requests without a passphrase
        are no-ops.

        Args:
            user_passphrase: The per-request passphrase for zero-knowledge BYOK decryption.
        """
        if not user_passphrase:
            return

        # Check if we're using USER_BYOK for LLM
        from kestrel_sdk.payer_policy import PayerKind, ResourceClass
        policy = self._resolve_payer_policy()
        if policy.llm.kind != PayerKind.USER_BYOK:
            return

        # Re-resolve with the passphrase
        from kestrel_sovereign.services.payer_resolver import FoundationPayerResolver
        host_db = await self._payer_host_db(policy.llm)
        resolver = FoundationPayerResolver(
            policy,
            db=self._raw_storage.db if self._raw_storage else None,
            host_db=host_db,
        )
        resolved = await resolver.resolve_for(
            self.did,
            ResourceClass.LLM,
            user_passphrase=user_passphrase,
        )

        # Update the LLM service's key resolver
        if resolved.enabled and resolved.key_resolver and hasattr(self, 'llm_service'):
            self.llm_service.key_resolver = resolved.key_resolver
            logging.info(
                f"Refreshed USER_BYOK LLM resolver for agent {self.did[:30]}... "
                f"with per-request passphrase"
            )

    def _build_shared_pool_postgres_backend(self):
        """Build this agent's storage backend over its host-supplied pool."""

        from kestrel_sovereign.storage.db.postgres import PostgresBackend

        return PostgresBackend.from_pool(
            self.pg_pool,
            advisory_dsn=(
                None
                if self._shared_postgres_advisory_backend is not None
                else self._explicit_advisory_dsn
            ),
            advisory_backend=self._shared_postgres_advisory_backend,
            execution_custody=getattr(self, "_execution_custody", None),
        )

    async def initialize(self) -> None:
        """Boot the agent as an explicit, ordered, rollback-safe phase sequence.

        Replaces the old ``if self._raw_storage is None:`` monolith (#2522).
        Boot advances NOT_STARTED -> IN_PROGRESS -> READY, or -> FAILED (with a
        reverse-order rollback of every resource the partial boot acquired) on
        any phase failure. Idempotent when already READY. A prior FAILED boot is
        terminal: a retry is refused with :class:`AgentBootError` (close/rebuild
        first) so readiness can never run on partial state.
        """
        state = self._boot_state
        if state is BootPhaseState.READY:
            return
        if state is BootPhaseState.IN_PROGRESS:
            raise AgentBootError(
                "initialize() is already in progress for this agent; "
                "concurrent/re-entrant boot is not supported."
            )
        if state is BootPhaseState.FAILED:
            raise AgentBootError(
                "agent boot previously failed and its partial state was rolled "
                "back; construct a fresh agent (or shutdown() this one) before "
                "retrying — a partial-state retry is refused."
            )
        from kestrel_sovereign.execution_custody import retire_process_runtime_custody

        ctx = BootContext(
            logger_=logging.getLogger(__name__),
            custody=self._resource_custody(),
            before_rollback=lambda: retire_process_runtime_custody(
                getattr(self, "_execution_custody", None)
            ),
        )
        self._boot_context = ctx

        def _set_state(new_state: BootPhaseState) -> None:
            if new_state is BootPhaseState.READY:
                from kestrel_sovereign.execution_custody import require_execution_work
                require_execution_work(self)
            self._boot_state = new_state
            ready = getattr(self, "_runtime_publication_ready", None)
            if isinstance(ready, asyncio.Event):
                if new_state is BootPhaseState.READY and not self.maintenance_boot:
                    ready.set()
                else:
                    ready.clear()

        try:
            from kestrel_sovereign.execution_custody import bind_execution_runtime

            with bind_execution_runtime(self):
                await run_boot_sequence(self._boot_phases(), ctx, _set_state)
        except asyncio.CancelledError as exc:
            if self._host_authority_boot_expired:
                raise PersistedSpawnMandateExpiredError(
                    "Persisted spawn mandate expired during active agent boot"
                ) from exc
            raise
        finally:
            # The watchdog remains armed until AgentManager transfers expiry
            # custody, but it may cancel this task only while boot phases are
            # actually running.  The same task continues through manager-side
            # publication; cancelling it in that admission gap turns mandate
            # expiry into an unrelated caller/fleet cancellation.
            if vars(self).get("_host_authority_active_boot_task") is (
                asyncio.current_task()
            ):
                vars(self).pop("_host_authority_active_boot_task", None)
            # A successful hosted boot has active providers, signal sources,
            # heartbeat, and feature workers, but it does not yet have a
            # committed manager/lifecycle TTL owner.  Keep the exact signed
            # deadline armed across that admission gap.  AgentManager retires
            # it only after transferring expiry custody to SpawnedAgentLifecycle
            # (or while rolling the private candidate back).
            if self._boot_state is not BootPhaseState.READY:
                self._disarm_host_authority_boot_deadline()
            if self._boot_state is BootPhaseState.FAILED and not (
                self._release_serving_record()
            ):
                ctx.note_retained("serving record")

    def _disarm_host_authority_boot_deadline(self) -> None:
        """Retire the pre-publication mandate watchdog after a safe handoff."""

        disarm_host_authority_deadline(self)

    def _boot_phases(self) -> list[BootPhase]:
        """The ordered boot phases — this order IS the dependency contract.

        Each phase declares the resources it deliberately RETAINS on failure
        via ``retained``; everything else it acquires is registered for
        reverse-order rollback on the :class:`BootContext`.
        """
        return [
            BootPhase("storage_privacy", self._boot_phase_storage_privacy),
            BootPhase(
                "host_authority_preflight",
                self._boot_phase_host_authority_preflight,
            ),
            BootPhase(
                "a2a_observability_signals",
                self._boot_phase_a2a_observability_signals,
            ),
            BootPhase(
                "providers_payer_sync", self._boot_phase_providers_payer_sync
            ),
            BootPhase(
                "identity_constitution_features",
                self._boot_phase_identity_constitution_features,
                retained=(
                    "agent identity graph node (durable; reused on a fresh retry)",
                ),
            ),
            BootPhase(
                "memory_bootstrap_context",
                self._boot_phase_memory_bootstrap_context,
            ),
            BootPhase(
                "periodic_services_readiness",
                self._boot_phase_periodic_services_readiness,
            ),
            BootPhase(
                "host_authority_deadline",
                self._boot_phase_host_authority_deadline,
            ),
        ]

    async def _boot_phase_host_authority_preflight(
        self,
        _ctx: BootContext,
    ) -> None:
        """Freeze durable lineage and let a host verify it before active boot.

        Storage is the first phase dependency needed to read ``spawned_by``.
        Running this as the next phase keeps a rejected signed child from
        initializing providers, signal sources, features, workers, or child
        processes before AgentManager verifies its live parent and signature.
        The same immutable projection is then used for feature ceilings and
        runtime restriction hooks later in boot; it is never re-read across an
        authority-check-to-feature-use race.
        """

        if self.did and self.storage is not None:
            from kestrel_sovereign.spawn.mandate_reload import read_spawn_mandate

            self._persisted_spawn_mandate = await read_spawn_mandate(
                self.storage,
                self.did,
            )
        preflight = self._host_authority_preflight
        mandate = self._persisted_spawn_mandate
        signed_spawn_authority = (
            isinstance(mandate, SpawnMandate)
            and bool(mandate.parent_signature)
        )
        if preflight is None and self.did:
            # The host witness is deliberately independent of the child's
            # mutable storage.  Consult it even when ``spawned_by`` is absent:
            # deleting a child-owned receipt must never promote a delegated
            # identity into an unrestricted standalone root. Hosted boots skip
            # this standalone-manager lookup because their injected preflight
            # owns the manager's exact base directory and performs the full
            # check.
            from kestrel_sovereign.multi_agent.config import LocalAgentConfig
            from kestrel_sovereign.spawn.authority_registry import (
                SpawnAuthorityRegistry,
                spawn_authority_host_base_dir,
            )

            registry = SpawnAuthorityRegistry(
                spawn_authority_host_base_dir(self.storage_path)
            )
            host_witness = registry.get(self.did)
            pending_slot = None
            authoritative_slot = None
            if self.storage_path is not None:
                storage_dir = Path(self.storage_path).expanduser().resolve().parent
                # Only ``data_dir`` participates in slot identity.  The port is
                # an operational field required by LocalAgentConfig but cannot
                # widen or narrow this authority lookup.
                slot_config = LocalAgentConfig(data_dir=storage_dir, port=1024)
                pending_slot = registry.pending_for_slot(
                    child_name=storage_dir.name,
                    config=slot_config,
                )
                authoritative_slot = registry.authoritative_for_slot(
                    child_name=storage_dir.name,
                    config=slot_config,
                )
            if pending_slot is not None:
                raise RuntimeError(
                    "Refusing direct boot for a data slot with pending spawn "
                    "authority; the producing host must settle inception"
                )
            if host_witness is not None or authoritative_slot is not None:
                raise RuntimeError(
                    "Refusing direct boot for a DID or data slot governed by a "
                    "host spawn witness; managed parent authority and its "
                    "matching local receipt are required"
                )
        if signed_spawn_authority and preflight is None:
            raise RuntimeError(
                "Refusing signed spawned-child boot without a host authority "
                "verifier"
            )
        if preflight is not None:
            if not callable(preflight):
                raise TypeError("host authority preflight must be callable")
            await preflight(self)
            # The host may have repaired an unsigned edge during preflight.
            # Re-read the adopted projection instead of classifying authority
            # from the stale pre-callback snapshot.
            mandate = self._persisted_spawn_mandate
            if (
                isinstance(mandate, SpawnMandate)
                and mandate.parent_signature
                and mandate.ttl_seconds > 0
            ):
                arm_host_authority_deadline(self, mandate)

    async def _boot_phase_host_authority_deadline(
        self,
        _ctx: BootContext,
    ) -> None:
        """Refuse a boot that suppressed cancellation past signed expiry."""

        mandate = self._persisted_spawn_mandate
        if (
            self._host_authority_boot_expired
            or (
                self._host_authority_preflight is not None
                and isinstance(mandate, SpawnMandate)
                and mandate.parent_signature
                and mandate.ttl_seconds > 0
                and remaining_spawn_ttl_seconds(
                    mandate.created_at,
                    mandate.ttl_seconds,
                ) <= 0
            )
        ):
            raise PersistedSpawnMandateExpiredError(
                "Persisted spawn mandate expired during active agent boot"
            )

    def _serving_data_dir(self) -> Optional[Path]:
        """The data directory this agent serves, when it has one on disk."""
        storage_path = self.storage_path
        if not isinstance(storage_path, (str, PurePath)):
            return None
        if str(storage_path) in ("", ":memory:"):
            return None
        # The directory, resolved: a guard resolves the registered data dir
        # the same way, while resolving a symlinked database file would name
        # the directory it points into.
        return Path(storage_path).expanduser().parent.resolve()

    def _record_serving(self) -> None:
        """Record that this process serves the agent, before boot reads anything.

        A guard that must not change an agent beneath a live process —
        ``kestrel update --no-restart`` replacing the constitution its
        integrity audit reads, an offline reanchor writing its database —
        finds it by this record however it was launched (#3522). It is
        removed only by :meth:`_release_serving_record`.

        Raises:
            OSError: The record cannot be written. Boot fails rather than
                serve an agent those guards cannot see.
        """
        from kestrel_sovereign.multi_agent.liveness import ServingRecord

        data_dir = self._serving_data_dir()
        if data_dir is None or self._serving_record is not None:
            return
        self._serving_record = ServingRecord.acquire(
            data_dir, storage_path=Path(self.storage_path)
        )

    def _resource_custody(self) -> ResourceCustody:
        """The tracker of the resources this agent holds (#3522)."""
        custody = vars(self).get("_custody")
        if custody is None:
            custody = ResourceCustody()
            self._custody = custody
        return custody

    def _unreleased_feature_registry(self) -> list[tuple[Optional[str], Feature]]:
        """Feature instances whose teardown has not succeeded, with their keys.

        The owner registry a failed feature cleanup leaves its instance in, so
        that boot rollback and shutdown can find it and retry (#3522). It holds
        instances a failed unload dropped from ``self.features`` and instances
        whose registration failed before they ever reached it. An instance
        leaves only once a teardown or shutdown of it succeeds.
        """
        registry = vars(self).get("_unreleased_features")
        if registry is None:
            registry = []
            self._unreleased_features = registry
        return registry

    def _keep_unreleased_feature(
        self, feature_key: Optional[str], feature: Feature
    ) -> None:
        registry = self._unreleased_feature_registry()
        if not any(held is feature for _key, held in registry):
            registry.append((feature_key, feature))

    def _forget_unreleased_feature(self, feature: Feature) -> None:
        registry = self._unreleased_feature_registry()
        registry[:] = [(key, held) for key, held in registry if held is not feature]

    def _unreleased_features_not_loaded(self) -> list[tuple[Optional[str], Feature]]:
        """The unreleased features that are not also in ``self.features``."""
        loaded = list(self.features.values())
        return [
            (key, feature)
            for key, feature in self._unreleased_feature_registry()
            if not any(feature is other for other in loaded)
        ]

    def _release_serving_record(self) -> bool:
        """Remove this process's serving record once nothing is held.

        The one gate the boot rollback and the shutdown both use (#3522). The
        record stays while any resource the agent acquired lacks a confirmed
        release: whatever still holds it may still read or write the agent's
        data, so the guards must keep reporting the agent served. A record
        that stays goes stale once this process exits.

        Returns:
            Whether no record is left naming this process.
        """
        record = getattr(self, "_serving_record", None)
        if record is None:
            return True
        held = self._resource_custody().held
        if held:
            logging.info(
                "Keeping serving record %s: release of %s not confirmed",
                record.path,
                ", ".join(held),
            )
            return False
        try:
            record.release()
        except OSError as exc:
            # Left behind, it names this process, so a guard reads the agent
            # as served until the process exits: a refusal, never a pass. The
            # handle stays, so a later call retries the removal.
            logging.warning(
                "Could not remove serving record %s: %s", record.path, exc
            )
            return False
        self._serving_record = None
        return True

    async def _boot_phase_storage_privacy(self, ctx: BootContext) -> None:
        """Phase 1 — storage + privacy. Cold-restore, raw/privacy storage, constitution runtime state, embedding-pin hydration, privacy agent, and the force-local-only embedding gate. Owns the primary DB connection."""
        self._record_serving()
        # The agent closes its LLM service at shutdown, and boot may start
        # provider clients with it from here on (#3522).
        if self.llm_service is not None and hasattr(self.llm_service, "close"):
            ctx.on_rollback("llm_service", self._boot_teardown_llm)
        await _cold_start_restore(self)

        # Assertion authority is minted only after this agent boot path has
        # resolved its DID.  Passing an agent_id to AsyncStorage is ordinary
        # resource scoping, not authority issuance; the opaque capability is
        # required for the normalized semantic assertion store on every backend.
        assertion_tenant_capability = (
            _resolve_authenticated_agent_assertion_capability(self.did, self.identity)
            if self.did
            else None
        )

        # Initialize async storage based on backend type
        if self._db_backend.lower() == "postgres" and (self.pg_pool or self._database_url):
            # PostgreSQL backend - reuse shared pool if available
            if self.pg_pool:
                # A PostgreSQL scheduler effect holds a session advisory gate
                # across target execution. Its bounded dedicated pool needs the
                # same DSN, never the shared operational pool, or a waiting
                # fence could consume the connection required for renewal/final
                # CAS. A missing DSN fails clearly at the first scheduler gate.
                pg_backend = self._build_shared_pool_postgres_backend()
                self._raw_storage = AsyncStorage(
                    backend=pg_backend,
                    agent_id=self.did,
                    llm_service=self.llm_service,
                    _assertion_tenant_capability=assertion_tenant_capability,
                    semantic_capabilities=self.semantic_capabilities,
                    sovereign_trust_root_path=getattr(self, "_sovereign_trust_root_path", None),
                )
                logging.info(f"Using shared PostgreSQL pool for Kestrel storage (agent: {self.did})")
            else:
                postgres_backend: Any = "postgres"
                if getattr(self, "_execution_custody", None) is not None:
                    from kestrel_sovereign.storage.db.postgres import PostgresBackend

                    postgres_backend = PostgresBackend(
                        self._database_url, execution_custody=self._execution_custody,
                    )
                self._raw_storage = AsyncStorage(
                    backend=postgres_backend,
                    dsn=self._database_url,
                    agent_id=self.did,
                    llm_service=self.llm_service,
                    _assertion_tenant_capability=assertion_tenant_capability,
                    semantic_capabilities=self.semantic_capabilities,
                    sovereign_trust_root_path=getattr(self, "_sovereign_trust_root_path", None),
                )
                logging.info(f"Using PostgreSQL backend for Kestrel storage (agent: {self.did})")
        else:
            # SQLite backend (default) - agent_id optional since each agent has own DB
            self._raw_storage = AsyncStorage(
                self.storage_path,
                agent_id=self.did,
                llm_service=self.llm_service,
                _assertion_tenant_capability=assertion_tenant_capability,
                semantic_capabilities=self.semantic_capabilities,
                sovereign_trust_root_path=getattr(self, "_sovereign_trust_root_path", None),
            )
            logging.info(f"Using SQLite backend for Kestrel storage: {self.storage_path}")

        # Register the reverse-order teardown BEFORE opening the connection.
        # ``AsyncStorage.initialize()`` may open the primary DB connection and
        # then raise partway (e.g. a failed migration), so registering the undo
        # only after it returns would leak that connection on a mid-initialize
        # failure (#2522 P1). The teardown null-guards + ``hasattr(raw, close)``
        # so closing a partially-initialized storage is safe; it also drops the
        # privacy wrapper / privacy agent set below.
        ctx.on_rollback("storage", self._boot_teardown_storage)
        # Agent-owned background work may use storage from here on, so it is
        # stopped just before storage closes (#3522).
        ctx.on_rollback("background_tasks", self._boot_teardown_background_tasks)
        await self._raw_storage.initialize()

        if getattr(self, "_llm_service_needs_native_usage", False):
            # A directly supplied pool/DSN is not represented by process env.
            # Reuse the now-initialized, custody-bound native agent database
            # before embeddings, boot audits or any provider/accounting call.
            # It remains storage-owned: LLM retirement must not close it.
            from kestrel_sovereign.llm.service import LLMService as NativeLLMService

            if isinstance(self.llm_service, NativeLLMService):
                self.llm_service._init_usage_tracking(usage_db=self._raw_storage.db)
            self._llm_service_needs_native_usage = False

        # The privacy mode is durable (#3554): every state holder below is
        # built in the mode this agent last recorded.
        await self._restore_recorded_privacy_mode()

        # Wrap storage with privacy-enforcing layer
        self.storage = PrivacyEnforcingStorage(self._raw_storage, self._privacy_mode)

        # Bring the birth record into the database this runtime reads (#2871)
        # BEFORE anything downstream consults the agent node. This position is
        # not a preference: the very next block treats a missing node as a
        # genuinely new identity and lets it establish a fresh constitution
        # anchor, and the block after it reads the agent's name. Reconciling
        # later would leave the agent anchored to the wrong constitution and
        # running as "Unnamed Agent" even once its record had arrived. It also
        # keeps the refusal ahead of every feature side effect and SESSION_START
        # hook, so a host that cannot produce a valid birth record does no
        # durable startup work before it stops.
        await self._reconcile_birth_record_with_runtime_database()

        # Distinguish a genuinely new identity from a legacy identity that
        # merely lacks the new runtime-state row. Only a genuine first boot
        # may establish its initial constitution anchor automatically; a
        # lookup failure is treated as existing/unknown and therefore
        # follows the fail-closed migration path.
        early_agent_node = None
        identity_lookup_succeeded = False
        try:
            early_agent_node = await self.storage.get_node(self.agent_id)
            identity_lookup_succeeded = True
        except Exception as exc:  # noqa: BLE001
            if is_execution_control_error(exc):
                raise
            logging.warning(
                "Could not load agent identity node for sync policy: %s",
                exc,
            )
        # Carry the identity node to the providers/sync phase (its
        # constitution-anchor gate reads it) — the single value that crosses a
        # phase boundary now that the body is split.
        ctx.early_agent_node = early_agent_node

        # Safe Mode and periodic-audit deadlines are authoritative runtime
        # state. Restore them before features can emit startup cognition or
        # the server can report readiness. Legacy agents receive a due-now
        # migration record; the full verification runs later in this same
        # initialize call, after feature/spawn constraints are available.
        await self._initialize_constitution_runtime_state(
            is_new_identity=(
                identity_lookup_succeeded and early_agent_node is None
            )
        )

        # #2290 — re-apply any previously-verified shared embedding-space
        # pins from the persisted parity record. ``_verified_space_pins`` is
        # process-local, so without this a restart would silently drop the
        # shared local/cloud space until an operator re-ran the parity probe,
        # stranding reindexed rows outside kNN. Best-effort; never blocks init.
        try:
            if self.llm_service and hasattr(
                self.llm_service, "hydrate_verified_space_pins"
            ):
                await self.llm_service.hydrate_verified_space_pins(
                    getattr(self._raw_storage, "db", None)
                )
        except Exception as exc:  # noqa: BLE001
            if is_execution_control_error(exc):
                raise
            logging.debug("Embedding-space pin hydration skipped: %s", exc)

        if early_agent_node is not None:
            self._is_test_instance = bool(
                early_agent_node.properties.get("is_test_instance", False)
            )
            self._test_cycle_id = early_agent_node.properties.get("test_cycle_id")
            self._agent_name = early_agent_node.properties.get("name", "Unnamed Agent")
            self._is_demo = bool(early_agent_node.properties.get("is_demo", False))

        # Initialize privacy agent. When the agent's kestrel.toml flips
        # ``[privacy] computer_access = true`` (#956), we build a
        # ``PrivacyConfig`` from the preset, set the flag, and pass that
        # in instead of the raw mode string. The flag is independent of
        # the preset by design (privacy.py comment: "must be opted into
        # explicitly"), so the only way to enable it on a running
        # agent is via this path.
        if self._privacy_computer_access:
            from kestrel_sovereign.privacy import (
                PrivacyConfig,
                privacy_mode_to_config,
            )
            base_cfg = privacy_mode_to_config(self._privacy_mode)
            opted_in = PrivacyConfig(
                storage=base_cfg.storage,
                processing=base_cfg.processing,
                sharing=base_cfg.sharing,
                assurance=base_cfg.assurance,
                audit=base_cfg.audit,
                computer_access=True,
            )
            self.privacy_agent = PrivacyAgent(self._raw_storage, opted_in)
        else:
            self.privacy_agent = PrivacyAgent(self._raw_storage, self._privacy_mode)

        # Bind the privacy gate for the embedding routing path
        # (#1492). The chat path threads force_local_only
        # explicitly, but embeddings are called from the storage
        # layer (e.g. AsyncConversationStore.add_conversation)
        # which has no direct view of privacy_agent. Routing this
        # through a callable keeps the embedding path honest
        # without each storage caller having to know about
        # privacy modes. Captured by reference — future
        # privacy-mode flips are picked up automatically.
        #
        # hasattr-guarded because tests / external integrations
        # inject lightweight LLM-service fakes that don't
        # implement this hook; matches the same pattern this
        # constructor already uses for other optional LLM-service
        # methods like ``attach_to_agent``.
        if hasattr(self.llm_service, "set_force_local_only_provider"):
            self.llm_service.set_force_local_only_provider(
                lambda pa=self.privacy_agent: (
                    not pa.privacy_config.allows_cloud_llm()
                )
            )

        # The continuation check reads its env when it runs (the server
        # imports it before loading .env); a malformed value fails the boot
        # here rather than a turn later (#3527).
        from kestrel_sovereign.turn_completion import continuation_check_settings

        continuation_check_settings()

        # Async completion pass for routes the sync registry build couldn't
        # bring up (e.g. an OpenRouter route with only a management key, now
        # completed via a bootstrap child key). Guard on iscoroutinefunction
        # rather than hasattr: MagicMock-based LLM-service fakes satisfy
        # hasattr (auto-attr) but are NOT awaitable, so a bare hasattr guard
        # would raise "MagicMock can't be awaited" in every such test. Only
        # await a genuine async finalize hook.
        finalize_providers = getattr(self.llm_service, "finalize_providers", None)
        if inspect.iscoroutinefunction(finalize_providers):
            # Pass the host-level store so the registry can persist + reuse
            # the OpenRouter bootstrap child key across restarts instead of
            # minting a new one every cold start. Resolve it (injected host
            # db, else the on-disk ``host.db``) so standalone/SQLite
            # deployments — not just multi-tenant embeddings — get the reuse.
            registry = getattr(self.llm_service, "provider_registry", None)
            needed = bool(getattr(registry, "_deferred_openrouter_routes", ()))
            await finalize_providers(host_db=await self._resolve_host_db(required=needed))


    async def _boot_phase_a2a_observability_signals(self, ctx: BootContext) -> None:
        """Phase 2 — A2A stores, observability, and the signal spine. TaskManager + its stores, the observability/feedback sinks, the enablement store, the SignalDispatcher/registries, and the core (always-on) signal sources."""
        # Native admission and context ownership share the primary connection.
        # AsyncStorage owns this backend; every A2A store borrows it so partial
        # boot rollback cannot retire storage still held by other services.
        tenant = os.environ.get("KESTREL_A2A_EPHEMERAL_TENANT")
        if tenant is not None and os.environ.get("KESTREL_DEPLOYMENT_PERSISTENCE") != "ephemeral_demo":
            raise ValueError("An ephemeral A2A tenant requires ephemeral_demo persistence")
        scope = (
            NativeRecipientScope(self.did) if tenant is None
            else NativeRecipientScope.for_ephemeral_activation(self.did, tenant)
        )
        await self._initialize_tool_effect_store()
        self.task_manager = TaskManager.from_backend(
            self._raw_storage._backend,
            scope=scope,
            owns_backend=False,
            hooks_manager=self.hooks_manager,  # Pass hooks manager for security
            on_task_complete=self._on_background_task_complete,  # For notifications
            # Inbound-task callback: when a peer creates a task
            # addressed to this agent, wake the cognition loop via
            # the dispatcher. Without this, peer-submitted tasks
            # sat SUBMITTED in the store with no autonomous trigger
            # — the missing piece behind every "I sent it, did you
            # get it?" thread (#645 / Emma↔Meridian).
            on_task_submitted=self._on_task_submitted,
            # Cancellation is durable before this callback fires.  The agent
            # uses it to suppress the matching queued cognition delivery so a
            # withdrawn task cannot execute from its inline signal payload.
            on_task_cancelled=self._on_task_cancelled,
            on_task_cancellation_started=self._on_task_cancellation_started,
            # Provider returns the in-flight cognition turn's
            # causation chain (serialized) so outbound A2A tasks
            # carry the lineage. The dispatcher sets the chain on
            # the agent before calling process_input for COGNITION
            # signals; local execute_skill reads it via this provider.
            # See #905 review P1 — without this, A→B→A loops would
            # restart at depth 1 every iteration.
            causation_chain_provider=self._provide_causation_chain,
        )
        # Register teardown BEFORE initialize: ``TaskManager.initialize()`` opens
        # its A2A store connections (task/session/observability/memory/feedback)
        # SEQUENTIALLY, so a later store's failure must still close the earlier
        # ones — registering the undo only after it returns would leak them on a
        # mid-initialize failure (#2522 P1).
        ctx.on_rollback("task_manager", self._boot_teardown_task_manager)
        await self.task_manager.initialize()

        feedback_store = self.task_manager.feedback_store
        observability_store = self.task_manager.observability_store
        # Expose the canonical stores for features and commands.
        self.feedback_store = feedback_store

        # Expose observability store for orchestrator instrumentation
        self.observability_store = observability_store

        # Wire the store into the per-agent LLMService so every chat /
        # generate / streaming call lands in a2a_llm_calls (#2236). The
        # service instruments all chokepoints but stays dark without
        # this attach — only features logging directly to the store
        # (e.g. reflection) showed up in the LLM Calls panel.
        if hasattr(self.llm_service, "set_observability_store"):
            self.llm_service.set_observability_store(observability_store)

        # Privacy-gate the observability sink at the layer boundary (F076).
        # Tool-call args and metadata are user content, so the sink must
        # honour the agent's privacy mode: EPHEMERAL/ISOLATED elide the
        # payload, ANONYMOUS anonymizes it. Bind the live privacy config by
        # reference (same pattern as set_force_local_only_provider) so
        # mid-session mode flips are picked up automatically.
        if hasattr(observability_store, "set_privacy_config_provider"):
            observability_store.set_privacy_config_provider(
                lambda pa=self.privacy_agent: pa.privacy_config
            )
        # Wire the EPHEMERAL safety-net sweep into the storage wrapper so
        # purge_ephemeral_session also scrubs any observability rows
        # authored during the ephemeral stint (F076). Tool-call args in
        # a2a_observability use the agent DID as agent_name (see the
        # log_tool_call callers), so scope by DID on both columns.
        if hasattr(self.storage, "set_observability_purge"):
            self.storage.set_observability_purge(
                lambda since, obs=observability_store, did=self.did: (
                    obs.purge_observability_since(
                        since, agent_did=did, agent_name=did
                    )
                )
            )

        # Per-agent enablement deltas (agent-driven feature/MCP-server
        # add/remove that must survive restart). Reuses the observability
        # backend so it lands in the agent's own DB. Initialized BEFORE
        # feature discovery so the reconcile-union below can read it.
        # Degrades to None (deltas disabled) rather than blocking init.
        self._feature_enablement_store = None
        try:
            from kestrel_sovereign.a2a.stores.unified.feature_enablement_store import (
                FeatureEnablementStore,
            )
            backend = observability_store.backend
            await backend.connect()  # idempotent — no-op if already connected
            store = FeatureEnablementStore(backend)
            await store.initialize()
            self._feature_enablement_store = store
        except Exception as e:  # noqa: BLE001 - never block init on this
            if is_execution_control_error(e):
                raise
            logging.warning(
                "FeatureEnablementStore unavailable; enablement deltas "
                "disabled (features still load from the bootstrap allowlist): %s",
                e,
            )

        # Initialize SignalDispatcher with the agent's existing
        # OrderedLockManager (shared with the turn lifecycle so
        # disjoint resource locks parallelize correctly) and a
        # signal_log store backed by the agent's primary database
        # connection. Source registrations land in the registry as
        # features/runners initialize — heartbeat (Phase 3, this PR)
        # is the first; scheduler/A2A/Stripe follow in Phases 4-6.
        from kestrel_sovereign.signals import (
            SignalDispatcher,
            SignalLogStore,
            SourceRegistry,
        )
        from kestrel_sovereign.waits import WaitRegistry

        # AsyncStorage owns the underlying DatabaseBackend; reuse it
        # so signal_log shares the agent's pool/connection rather than
        # opening a separate one to the same db.
        signal_log_store = SignalLogStore(self._raw_storage._backend)
        await signal_log_store.initialize()

        self.signal_registry = SourceRegistry()
        # Per-agent dispatch table for generic waits. Features register
        # one Waitable provider per handle kind in
        # post_all_features_loaded; the generic `wait("<kind>:<handle>")`
        # tool resolves kinds here. Mirrors signal_registry.
        self.wait_registry = WaitRegistry()
        self._ensure_feature_contribution_runtime()
        self.signal_log_store = signal_log_store
        self.dispatcher = SignalDispatcher(
            agent=self,
            registry=self.signal_registry,
            lock_manager=self._lock_manager,
            store=signal_log_store,
        )
        # Register teardown before durable initialization's first await.  That
        # initialization starts owner liveness before it finishes startup
        # recovery; a later boot-phase failure must cancel it and release even
        # a partially registered owner before storage rolls back.
        ctx.on_rollback("signal_dispatcher", self._boot_teardown_dispatcher)
        # The outcome-only signal_log is initialized above.  Initialize the
        # separate pending-delivery ledger during boot so external workflow
        # consumers can safely register before the first signal arrives.
        await self.dispatcher.initialize_durable_delivery()

        # Register the always-on core signal sources under an explicit
        # MANDATORY policy (#2522). These are boot-critical routing targets,
        # so a registration failure must abort boot — but as an ATOMIC batch:
        # if any one fails validation, register_batch removes the ones already
        # added in this batch, so a partial core source set never survives.
        # Each build_* is unconditional (not gated on any feature):
        #   a2a.task_complete    — peer-task completion wake (#889 Phase 5)
        #   a2a.task_submitted   — inbound peer-task wake (#645)
        #   a2a.peer_stop       — authenticated peer andon cord (#3169)
        #   stripe.deposit       — Stripe deposit webhook (UNTRUSTED COGNITION)
        #   a2a.question_answered— send_a2a_question resumption rail (#1444)
        #   wait.complete        — generic wait reconciler rail (#1860)
        #   wait.replay          — a wait wake whose event predates the
        #                          handle's last delivered wake (#3390)
        #   workflow rescue      — the six generic sources named by the
        #                          Workflows built-in stalled_work_rescue
        from kestrel_sovereign.signals import RegistrationPolicy
        from kestrel_sovereign.signals.sources.a2a import (
            build_a2a_task_complete_registration,
        )
        from kestrel_sovereign.signals.sources.a2a_question_answered import (
            build_a2a_question_answered_registration,
        )
        from kestrel_sovereign.signals.sources.a2a_task_submitted import (
            build_a2a_task_submitted_registration,
        )
        from kestrel_sovereign.signals.sources.peer_stop import (
            build_peer_stop_registration,
        )
        from kestrel_sovereign.signals.sources.wait import (
            build_wait_complete_registration,
        )
        from kestrel_sovereign.signals.sources.wait_replay import (
            build_wait_replay_registration,
        )
        from kestrel_sovereign.signals.sources.wallet import (
            build_stripe_deposit_registration,
        )
        from kestrel_sovereign.signals.sources.workflow_rescue import (
            build_workflow_rescue_registrations,
        )

        core_source_registrations = [
            build_a2a_task_complete_registration(),
            build_a2a_task_submitted_registration(),
            build_peer_stop_registration(self),
            build_stripe_deposit_registration(),
            build_a2a_question_answered_registration(),
            build_wait_complete_registration(),
            build_wait_replay_registration(),
            # Core hosts these provider-neutral registrations because the
            # Workflows built-in names them.  The sweep is deliberately the
            # echo-only implementation: an installed domain feature may feed
            # explicit candidates into a run, but it does not replace or own
            # the generic registration lifecycle.
            *build_workflow_rescue_registrations(),
        ]
        core_source_names = [reg.name for reg in core_source_registrations]
        self.signal_registry.register_batch(
            core_source_registrations, RegistrationPolicy.MANDATORY
        )
        # Unregister them in reverse if a later phase fails, so the discarded
        # boot leaves no orphan source registrations behind.
        ctx.on_rollback_unheld(
            "core_signal_sources",
            lambda names=list(core_source_names): self._boot_teardown_signal_sources(names),
        )

        # The A2A callbacks fire once, after their task transition commits.
        # Core-owned durable cognition consumers preserve those wakes across
        # Hold and restart; their drainers observe Release and resume the
        # unclaimed ledger rows without requiring a peer retry.
        from kestrel_sovereign.signals import DurableConsumerRegistration
        from kestrel_sovereign.signals.sources import a2a_cognition_consumers

        for consumer_id, source in a2a_cognition_consumers():
            await self.dispatcher.register_durable_consumer(
                DurableConsumerRegistration(
                    consumer_id=consumer_id,
                    source=source,
                    agent_id=self.did,
                    max_attempts=0,
                )
            )



    async def _boot_phase_providers_payer_sync(self, ctx: BootContext) -> None:
        """Phase 3 — storage providers, payer policy, and the sync service. Reads the identity node carried from phase 1 for the constitution-anchor gate."""
        # Initialize storage providers for features (reflection self-model, etc.)
        self.lighthouse_provider = None
        self.lighthouse_provider_error = None
        from kestrel_sovereign.storage.sync.service import (
            RemoteTierPolicyContext,
            SyncService,
            _remote_tiers_allowed,
        )

        agent_id = self.did or "default"
        state_dir = Path(self.storage_path).parent if self.storage_path else None
        early_agent_node = ctx.early_agent_node
        has_constitution_anchor = (
            bool(early_agent_node.properties.get("constitution_hash"))
            if early_agent_node is not None
            else False
        )
        remote_policy_context = RemoteTierPolicyContext(
            identity=agent_id,
            db_path=self.storage_path,
            is_test_instance=self.is_test_instance,
            has_constitution_anchor=has_constitution_anchor,
            is_sovereign_identity=bool(agent_id)
            and not str(agent_id).lower().startswith("did:test:"),
            privacy_mode=self._privacy_mode.value
            if hasattr(self._privacy_mode, "value")
            else str(self._privacy_mode),
        )

        def live_remote_policy_context() -> RemoteTierPolicyContext:
            privacy_mode = (
                self._privacy_mode.value
                if hasattr(self._privacy_mode, "value")
                else str(self._privacy_mode)
            )
            return RemoteTierPolicyContext(
                identity=agent_id,
                db_path=self.storage_path,
                is_test_instance=self.is_test_instance,
                has_constitution_anchor=has_constitution_anchor,
                is_sovereign_identity=bool(agent_id)
                and not str(agent_id).lower().startswith("did:test:"),
                privacy_mode=privacy_mode,
            )

        remote_policy_decision = _remote_tiers_allowed(remote_policy_context)

        # Storage path through PayerPolicy resolver. Honors the policy's
        # `storage` slot:
        #   NONE     → do not construct LighthouseProvider at all
        #   HOST_ENV → construct with the resolver as the single credential
        #              source (no constructor-time env-var bleed-through)
        #   SELF_WALLET → mint/store a Lighthouse key by signing the
        #                 auth challenge with the agent's secp256k1 key
        #
        # Cold-start restore (_cold_start_restore) is policy-unaware: it
        # runs before the agent's DB exists and so cannot consult the
        # policy. It does not need to: a Lighthouse account this policy kept
        # snapshots off answers "no snapshot", and that answer starts the
        # agent fresh only when GCS, if configured, answers it too (#4368).
        lighthouse_storage_permitted = False
        if not remote_policy_decision.allowed:
            logging.warning(
                "Remote storage providers skipped by policy: %s",
                remote_policy_decision.reason,
            )
        else:
            async def _resolve_storage():
                from kestrel_sovereign.storage.providers.lighthouse_provider import (
                    resolve_lighthouse_storage,
                )

                # Injected policy/host-db (multi-tenant embedding) take
                # precedence over the standalone kestrel.toml / on-disk host.db.
                # When no host master is configured, _resolve_host_db returns
                # None and the resolver falls back to the agent's db (which has
                # no host_service_keys rows → 'no host master' for delegated
                # kinds). See #1649.
                _policy = self._resolve_payer_policy()
                _host_db = await self._payer_host_db(_policy.storage)
                return await resolve_lighthouse_storage(
                    self.did,
                    policy=_policy,
                    db=self._raw_storage.db if self._raw_storage else None,
                    host_db=_host_db,
                    wallet_private_key=self._private_key,
                )

            # None under the NONE policy, or when the resolver supplies no
            # key. The agent's sovereignty exports, their thinning and their
            # health use this provider's key. Its state snapshots do not:
            # the snapshot target below uploads with the host's key (#2874).
            (
                self.lighthouse_provider,
                self.lighthouse_provider_error,
                lighthouse_storage_permitted,
            ) = await _build_lighthouse_provider(_resolve_storage)

        # Sync service — event-driven snapshots to all configured targets.
        # Targets are ordered by trust: Sovereign → Federated → Delegated → Expedient.
        # Snapshots fire on the scheduled backup or an explicit request. Shutdown
        # only records the remote snapshot as owed (#4028).
        self._sync_service = None
        if self._db_backend.lower() != "postgres" and self._sync_enabled and not self.maintenance_boot:
            try:
                from kestrel_sovereign.storage.sync.targets import (
                    GCSTarget,
                    TrustTier,
                )

                self._sync_service = SyncService(
                    db_path=self.storage_path,
                    policy_context=remote_policy_context,
                    policy_context_provider=live_remote_policy_context,
                )

                # Sovereign-operated: self-hosted IPFS. The historical
                # kestrel-ipfs VM is decommissioned, so absence or
                # unreachability is an explicit inactive state.
                sovereign_url = os.environ.get("SOVEREIGN_IPFS_URL")
                await _add_sovereign_ipfs_target_if_active(
                    self._sync_service,
                    agent_id=agent_id,
                    state_dir=state_dir,
                    sovereign_url=sovereign_url,
                )

                # Delegated: Lighthouse, on the host account cold-start
                # restore reads, when PayerPolicy.storage permits it.
                _add_lighthouse_snapshot_target(
                    self._sync_service,
                    storage_permitted=lighthouse_storage_permitted,
                    agent_id=agent_id,
                    state_dir=state_dir,
                )

                # Expedient: GCS (fast cloud backup)
                gcs_bucket = os.environ.get("GCS_BACKUP_BUCKET")
                if gcs_bucket:
                    self._sync_service.add_remote_target(
                        f"gs://{gcs_bucket}/kestrel/{agent_id}",
                        TrustTier.EXPEDIENT,
                        lambda: GCSTarget(
                            bucket=gcs_bucket,
                            agent_id=agent_id,
                            state_dir=state_dir,
                            project=os.environ.get("GCP_PROJECT"),
                            credentials_path=os.environ.get(
                                "GOOGLE_APPLICATION_CREDENTIALS"
                            ),
                        ),
                    )

                if self._sync_service.has_work:
                    await self._sync_service.start()
                    # Started a background sync worker — stop it on rollback.
                    ctx.on_rollback(
                        "sync_service", self._boot_teardown_sync_service
                    )
                else:
                    self._sync_service = None

            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logging.warning(f"Sync service init failed: {e}", exc_info=True)
                self._sync_service = None
        elif not self._sync_enabled:
            logging.info("Sync service disabled by configuration")


    async def _ensure_agent_node_present(self) -> "GraphNode":
        """Return the agent's identity node, fabricating it only when correct.

        A missing node in the runtime database is fabricated ONLY for a
        genuinely new agent. If on-disk identity material is present, an
        inception happened and its birth record is in a DIFFERENT database
        (#2878) — fabricating a placeholder here would mask the real identity
        (unnamed agent, no ``bootstrap_state``, nothing in Constitutional RAG)
        while every health surface still reports ok. Refuse loudly instead.
        """
        logging.info(f"Getting agent node from storage (agent_id={self.agent_id})")
        agent_node = await self.storage.get_node(self.agent_id)
        logging.info(f"Agent node retrieved: {agent_node is not None}")
        if agent_node is not None:
            return agent_node

        self._refuse_if_birth_record_in_another_database()

        from kestrel_sovereign.storage import GraphNode
        from kestrel_sovereign.storage.privacy_wrapper import (
            acquire_control_plane_capability,
        )
        agent_node = GraphNode(
            node_id=self.agent_id,
            node_type="agent",
            label=f"Agent {self.agent_id}",
            properties={"initialBalance": "100.0"},
        )
        # Trusted control-plane write: agent identity node. The capability
        # admits the durable identity write in a volatile mode (#2672).
        from kestrel_sovereign.storage.async_graph_store import NodeSwapResult

        created = await self.storage.compare_and_swap_node(
            self.agent_id, None, agent_node,
            capability=acquire_control_plane_capability(),
        )
        if created == NodeSwapResult.SWAPPED:
            logging.info("Agent node created")
            return agent_node
        # The initial absence was only a snapshot. Another native publisher
        # may already have anchored this DID and its terminal audit/history.
        # Never replace that winner with boot's provisional properties.
        winner = await self.storage.get_node(self.agent_id)
        if (
            created == NodeSwapResult.PREDICATE_FAILED
            and winner is not None
            and winner.node_type == "agent"
        ):
            return winner
        from kestrel_sovereign.identity.runtime_identity import IdentityReadinessError

        raise IdentityReadinessError(
            "birth_record", cause_type="AgentRootCreationConflict"
        )

    def _refuse_if_birth_record_in_another_database(self) -> None:
        """Refuse to fabricate an agent node when inception's birth record is
        in a database the runtime is not reading (#2878).

        The runtime just proved this agent's DID by loading its on-disk identity
        material (keys + DID document). Those artifacts ARE the evidence that an
        inception happened. If that inception's agent node is nonetheless absent
        from the runtime's database, the birth record was written elsewhere —
        classically a PostgreSQL host whose ``kestrel create`` wrote to the
        per-agent SQLite file the runtime never opens. Fabricating a placeholder
        node here would boot the agent unnamed, with no ``bootstrap_state`` and
        nothing in Constitutional RAG, while ``/health`` still reports ok. Fail
        loudly instead.

        A genuinely new agent — no prior inception, so ``self.identity`` is None
        — is unaffected: creating its node is correct, and this returns.
        """
        if self.identity is None:
            return
        agent_dir = (
            str(Path(self.storage_path).parent) if self.storage_path else "(unknown)"
        )
        # Detailed operator context (directory + backend) goes to the log, not
        # into the public-safe IdentityReadinessError message.
        logging.error(
            "Birth record missing from the configured runtime database "
            "(backend=%s) for agent %s: on-disk identity material is present in "
            "%s but its agent node is absent from the runtime database. "
            "Inception wrote the birth record to a different database. Refusing "
            "to boot with a fabricated placeholder identity.",
            self._db_backend,
            self.agent_id,
            agent_dir,
        )
        from kestrel_sovereign.identity.runtime_identity import (
            IdentityReadinessError,
        )

        raise IdentityReadinessError(
            "birth_record", cause_type="BirthRecordDatabaseMismatch"
        )

    async def _reconcile_birth_record_with_runtime_database(self) -> None:
        """Copy inception's birth record into the runtime database (#2871).

        ``kestrel create`` writes the birth record into the SQLite it opens in
        the agent's directory. A host configured for PostgreSQL then boots the
        agent against PostgreSQL, where the record does not exist — the agent
        came up unnamed, with no ``bootstrap_state`` and nothing in
        Constitutional RAG, while ``/health`` reported ok. The local file stays
        (twelve places read its existence as the fact that a directory IS an
        agent); the record is copied out of it into the database the runtime
        actually reads.

        Runs on every boot, and is a no-op on every ordinary SQLite deployment
        because there the runtime database and the anchor are the same file.
        When a copy IS needed it is idempotent, so an interrupted pass is
        finished by the next boot instead of stranding a half-written record —
        which is why this lives here and not inside inception, where a failed
        copy would leave the anchor on disk, the next ``kestrel create``
        refusing, and nothing left to retry.

        If the record still does not agree with the anchor after a copy, boot
        stops with ``IdentityReadinessError("birth_record")`` rather than
        continuing on the claim that the copy happened.
        """
        if self.identity is None:
            # No prior inception, so there is no birth record to copy. Node
            # creation for a genuinely new agent is correct and happens later.
            return

        from kestrel_sovereign.identity.birth_record import (
            anchor_holds_birth_record,
            diagnose_birth_record,
            diagnose_runtime_birth_record,
            local_anchor_path,
            replicate_birth_record,
            runtime_database_is_the_anchor,
        )

        anchor = local_anchor_path(self.storage_path)
        if anchor is None:
            return
        runtime_db = getattr(self._raw_storage, "db", None)
        if runtime_db is None:
            return
        if runtime_database_is_the_anchor(runtime_db, anchor):
            return

        from kestrel_sovereign.identity.runtime_identity import (
            IdentityReadinessError,
        )
        from kestrel_sovereign.storage.async_database import AsyncDatabase

        # Ask the runtime database first, and open the anchor only if it has
        # something to answer. Opening the anchor runs its migrations and
        # ownership backfills, so a corrupt, read-only or half-deleted
        # kestrel_prime.db would otherwise refuse a boot whose runtime record is
        # complete — a file this host does not need any more deciding whether it
        # may start.
        shortfall = await diagnose_runtime_birth_record(
            runtime_db=runtime_db, agent_did=self.agent_id,
        )
        if not shortfall:
            return
        if shortfall.identity:
            from kestrel_sovereign.identity.birth_record import (
                assert_birth_replay_custody,
            )

            try:
                await assert_birth_replay_custody(runtime_db, self.agent_id)
            except ValueError as exc:
                raise IdentityReadinessError(
                    "birth_record", cause_type="BirthRecordReplayRefused"
                ) from exc

        from kestrel_sovereign.execution_custody import _host_identity_anchor_access

        with _host_identity_anchor_access(anchor):
            anchor_db = None
            copy_committed = False
            try:
                # Opening the anchor brings its schema up to date, exactly as a
                # SQLite host would at every boot. Its birth record is only read.
                anchor_db = await AsyncDatabase.sqlite(str(anchor))
                if not await anchor_holds_birth_record(
                    anchor_db=anchor_db, agent_did=self.agent_id
                ):
                    # Nothing to copy. The verdict is decided by WHAT is short, not
                    # by whether an anchor happens to exist — identical damage must
                    # not boot on one host and refuse on another.
                    logging.warning(
                        "Birth record for %s is incomplete in the runtime database "
                        "(%s) and the local anchor %s holds no record to repair it "
                        "from.",
                        self.agent_id, shortfall.describe(), anchor,
                    )
                    self._record_birth_record_shortfall(shortfall)
                    return

                # The shortfall drives the repair; this comparison is for the
                # operator, naming which rows the anchor can supply. Gating on it
                # instead would silently skip the one condition only the runtime
                # check detects — a governing edge whose node is unreadable.
                divergence = await diagnose_birth_record(
                    runtime_db=runtime_db,
                    anchor_db=anchor_db,
                    agent_did=self.agent_id,
                )
                logging.warning(
                    "Birth record for %s is incomplete in the runtime database "
                    "(%s); against the local anchor %s: %s. Replicating "
                    "(backend=%s).",
                    self.agent_id,
                    shortfall.describe(),
                    anchor,
                    divergence.describe() or "no rows missing",
                    self._db_backend,
                )
                result = await replicate_birth_record(
                    runtime_db=runtime_db,
                    anchor_db=anchor_db,
                    agent_did=self.agent_id,
                )
                copy_committed = True
                logging.info(
                    "Replicated birth record for %s into the runtime database: %s",
                    self.agent_id,
                    result.describe(),
                )

                # Verify rather than assume. A pass that reports success but left
                # the record incomplete is precisely the failure this whole cluster
                # of issues is about — a durable claim nobody observed.
                #
                # Asked of the runtime alone, deliberately: the question is whether
                # this agent can now be who it is, not whether it matches a frozen
                # snapshot. Re-comparing against the anchor would refuse forever
                # over differences replication correctly declines to make — a
                # reanchored constitution, chunks already indexed here.
                remaining = await diagnose_runtime_birth_record(
                    runtime_db=runtime_db, agent_did=self.agent_id,
                )
                self._record_birth_record_shortfall(remaining)
            except IdentityReadinessError:
                raise
            except Exception as exc:  # noqa: BLE001
                if is_execution_control_error(exc):
                    raise
                # A failed copy is judged by the same rule as a completed one: what
                # is the runtime database actually short of? Every raise site in
                # replicate_birth_record is an ANCHOR-integrity problem — an
                # unwitnessed edge, a file row with no bytes, the anchor failing to
                # open — and so is a transient fault mid-copy. Refusing on all of
                # them unconditionally would brick an agent whose own identity is
                # intact and which boots on origin/main today, and would tell its
                # operator to "re-incept against this backend", which for a dropped
                # connection is destructive advice.
                #
                # ``shortfall`` is the pre-replication diagnosis, so it describes
                # the runtime as this pass found it. Identity gaps still refuse.
                logging.error(
                    "Could not replicate the birth record for %s from %s into the "
                    "configured runtime database (backend=%s): %s",
                    self.agent_id, anchor, self._db_backend, exc, exc_info=True,
                )
                # ``shortfall`` is the pre-replication diagnosis. It is exact for a
                # raise inside the copy's transaction, which rolled back; for one
                # after the commit it can name something already repaired, so
                # re-diagnose when the copy is known to have landed.
                verdict = shortfall
                if copy_committed:
                    try:
                        verdict = await diagnose_runtime_birth_record(
                            runtime_db=runtime_db, agent_did=self.agent_id,
                        )
                    except Exception as error:  # noqa: BLE001 - keep the older, safe verdict
                        if is_execution_control_error(error):
                            raise
                        pass
                self._record_birth_record_shortfall(verdict, retryable=True)
            finally:
                if anchor_db is not None:
                    import sys

                    from kestrel_sovereign.storage.async_database import (
                        _close_owned_database,
                    )

                    await _close_owned_database(anchor_db, sys.exception())

    def _record_birth_record_shortfall(self, divergence, *, retryable=False) -> None:
        """Decide the verdict on WHAT is short, and leave a trace either way.

        ``identity`` — no agent node, or a fabricated placeholder — is #2878's
        condition, and boot refuses on it here rather than fifty lines later in
        ``_ensure_agent_node_present``, which only ever inspects the node's
        presence. Refusing here also keeps it ahead of every feature side
        effect, and makes the verdict independent of whether a local anchor
        exists: identical damage must not boot on one host and refuse on
        another.

        ``capability`` — no governing edge, an unreadable governing target, no
        retrievable constitution chunks — is NOT refused. Replication has
        already repaired whatever the anchor could supply; what is left is
        unobtainable, and every retry produces the same result. Refusing would
        turn an agent that boots today into one that never boots again, with no
        verb to fix it. It is recorded instead, so ``/health/detailed`` names
        the loss. #2871's defect was that this loss was SILENT; naming it is
        the fix.

        ``retryable`` distinguishes the two ways a capability can be short. A
        completed pass that could not supply it means the anchor does not have
        it and no restart will change that. A pass that DIED — a dropped
        connection, a locked file — is usually transient, and telling the
        operator it is unrepairable sends them to rebuild an anchor when a
        restart would have fixed it.
        """
        self._birth_record_shortfall = list(getattr(divergence, "capability", []))
        self._birth_record_shortfall_retryable = bool(retryable)
        if self._birth_record_shortfall:
            logging.error(
                "Birth record for %s is still incomplete (%s). The agent will "
                "boot without it. %s",
                self.agent_id,
                "; ".join(self._birth_record_shortfall),
                (
                    "The copy failed this pass; a restart may complete it."
                    if retryable
                    else "The local anchor cannot supply it, so no retry will "
                    "— see /health/detailed."
                ),
            )
        identity_failures = list(getattr(divergence, "identity", []))
        if identity_failures:
            from kestrel_sovereign.identity.runtime_identity import (
                IdentityReadinessError,
            )

            logging.error(
                "Birth record for %s does not establish its identity in the "
                "configured runtime database (%s). Refusing to boot.",
                self.agent_id,
                "; ".join(identity_failures),
            )
            raise IdentityReadinessError(
                "birth_record", cause_type="BirthRecordIdentityMissing"
            )

    def _warn_unmatched_isolated_runtime_idle_timeouts(
        self, discovered_features: tuple[Any, ...] | list[Any]
    ) -> None:
        """Make typoed pre-discovery lifecycle overrides operator-visible."""

        idle_timeouts = self.__dict__.get("isolated_runtime_idle_timeouts", {})
        if not isinstance(idle_timeouts, Mapping):
            return
        discovered_names = {feature.name for feature in discovered_features}
        for unmatched_name in sorted(set(idle_timeouts) - discovered_names):
            logging.warning(
                "Ignoring isolated runtime idle timeout override for undiscovered "
                "feature %s",
                unmatched_name,
            )

    async def _boot_phase_identity_constitution_features(self, ctx: BootContext) -> None:
        """Phase 4 — identity name, constitution overlay verification (BEFORE feature discovery), feature discovery/enablement/registration, the durable agent node, the startup constitution audit, and LLM payer policy."""
        # Resolve agent name BEFORE features so features can use it
        # (e.g. PeersFeature._get_own_name() reads self._agent_name)
        _agent_node = await self.storage.get_node(self.agent_id)
        if _agent_node:
            self._agent_name = _agent_node.properties.get("name", "Unnamed Agent")
        else:
            self._agent_name = "Unnamed Agent"
        # Upgrade the observability display name from the construction-time
        # floor to the authoritative graph-node name (#2602), so every span
        # emitted for the rest of initialize() — genesis audit, feature init
        # — and by non-fleet agents (single-agent host, CLI/REPL) that never
        # reach the registrar carries the real name. ``_register_agent``
        # overrides this with the registered routing key for fleet members.
        if _agent_node:
            self._set_display_name(self._agent_name)

        # Verify the per-agent constitution overlay against its anchor BEFORE
        # feature discovery (#1722). ComputerUseFeature.initialize() reads
        # _granted_capabilities() to build its backend; if the overlay were
        # verified later, a legitimate anchored overlay's grants would be
        # ignored at feature-init time and the backend would never build.
        # For a brand-new agent the identity node doesn't exist yet → no
        # anchor → an overlay (if present) stays unverified until anchored,
        # which is the correct fail-closed default.
        try:
            ok, msg = await self.verify_constitution_overlay()
            if not ok:
                logging.warning("Constitution overlay not trusted: %s", msg)
        except Exception as e:  # noqa: BLE001 - never block init on this
            if is_execution_control_error(e):
                raise
            logging.warning("Constitution overlay verification errored: %s", e)
            self.constitution_overlay_verified = False

        grants_verified, grants_error = await self._refresh_constitution_host_grants(_agent_node)
        if not grants_verified:
            logging.critical("Constitution governing integrity verification failed: %s", grants_error)

        # Auto-discover and register features from features/ directory
        # Features can be disabled via KESTREL_DISABLED_FEATURES env var
        # Per-agent feature profiles filter via allowed_features — the
        # config bootstrap set unioned with agent-driven enablement deltas
        # from the DB. This is the READ side of the primitive; the production
        # writers (FeatureFeaturesFeature.feature_add/remove + MCPAgent
        # enable/disable, which call persist_feature_enablement) land in the
        # follow-up PRs. With no deltas the effective set == the bootstrap
        # allowlist, so behavior is unchanged today.
        effective_features, disabled_features = await self._restart_feature_policy()
        discovered_features = discover_features(
            self, allowed_features=effective_features
        )
        self._warn_unmatched_isolated_runtime_idle_timeouts(discovered_features)
        # Register the feature teardown BEFORE the loop so a failure partway
        # through registration (or in post_all_features_loaded below) rolls back
        # every feature already initialized — each feature.initialize() may have
        # opened connections or started workers.
        ctx.on_rollback_unheld("features", self._boot_teardown_features)
        enabled_discovered_features = tuple(
            feature
            for feature in discovered_features
            if feature.name not in disabled_features
        )
        try:
            prepared_contributions = self._prepare_feature_contribution_transition(
                enabled_discovered_features
            )
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as preparation_error:
            if is_execution_control_error(preparation_error):
                await enter_feature_lifecycle_safe_mode(
                    self, "Startup feature preflight reported unresolved native control",
                    preparation_error, features=enabled_discovered_features,
                )
            raise
        self._record_contribution_rejections(prepared_contributions)
        for feature, prepared_item in prepared_contributions.activatable(
            enabled_discovered_features
        ):
            await self._register_startup_feature(
                feature,
                prepared_contributions=prepared_item,
            )
        verify_mandatory_feature_set(
            self.features,
            stage="agent readiness",
        )

        # Notify all features that discovery is complete (cross-feature wiring)
        for feature in self.features.values():
            try:
                await feature.post_all_features_loaded(self)
            except Exception as exc:
                if is_execution_control_error(exc):
                    raise
                from kestrel_sovereign.multi_agent.config import MANDATORY_FEATURES

                if type(feature).__name__ in MANDATORY_FEATURES:
                    raise MandatoryFeatureReadinessError(
                        type(feature).__name__,
                        "post-load wiring",
                        "could not finish cross-feature wiring",
                    ) from exc
                raise
        self._post_all_features_loaded_complete = True
        logging.info("post_all_features_loaded called for all features")

        # Feature references resolved lazily via properties
        logging.info("Feature references available via lazy properties")

        # Initialize state
        self.conversations = {}
        self.extension = None
        self._session_briefed = False
        self._constitution_verified = False
        logging.info("State initialized")

        # Fire SESSION_START hook
        if self.hooks_manager and not self.maintenance_boot:
            from kestrel_sdk.hooks.base import HookEvent, HookInput
            hook_input = HookInput(
                session_id="agent_init",
                hook_event_name=HookEvent.SESSION_START.value,
            )
            await self.hooks_manager.execute_hooks_parallel(
                HookEvent.SESSION_START, hook_input
            )

        # Ensure agent graph node exists (fabricates only for a genuinely new
        # agent; refuses when a birth record exists in another database — #2878).
        agent_node = await self._ensure_agent_node_present()

        # A missing durable row or an audit older than 24 hours must be
        # resolved before initialize() can make this agent visible as
        # ready. A failure enters durable Safe Mode; a success advances the
        # deadline but never auto-clears an already-restored Safe Mode.
        await self._audit_constitution_on_startup()

        # Load prompts from external files (fallback to embedded defaults)
        self.prompt_template = _load_prompt_file(
            SYSTEM_PROMPT_FILE,
            fallback=self._get_default_system_prompt()
        )
        self.user_prompt_template = user_prompt_template()

        # Check if this is a test instance and load disclosure if so
        self._is_test_instance = agent_node.properties.get("is_test_instance", False)
        self._test_cycle_id = agent_node.properties.get("test_cycle_id")
        self._agent_name = agent_node.properties.get("name", "Unnamed Agent")
        # #766: server-side demo-isolation rail — agents flagged here
        # bypass the destructive-op refusal that protects live agents.
        self._is_demo = bool(agent_node.properties.get("is_demo", False))

        if self._is_test_instance:
            logging.info(f"TEST INSTANCE detected: {self._agent_name} (cycle: {self._test_cycle_id})")
            self._load_test_disclosure(agent_node.properties)
        if self._is_demo:
            logging.info(f"DEMO AGENT detected: {self._agent_name} — destructive ops permitted")

        # LLM path through PayerPolicy resolver. Phase 3a ships:
        #   NONE     → flag the agent's LLMService disabled (Phase 3b
        #              adds the _check_policy guard on generation
        #              entry points that honors this flag).
        #   HOST_ENV → no-op; the shared key already serves this agent.
        #   HOST_MASTER_PROVISIONED / SPONSOR → call use_agent_key
        #              against the agent's previously-provisioned key
        #              (back-compat with manual provisioning via
        #              scripts/provision_agent_openrouter.py). Phase 3c
        #              wires the resolver to mint child credentials
        #              automatically when none exist yet.
        #   SELF_WALLET → NotImplementedError (deferred indefinitely
        #                 per support matrix; x402-native LLM is not
        #                 a today-shippable contract).
        try:
            from kestrel_sdk.payer_policy import ResourceClass

            from kestrel_sovereign.services.payer_resolver import (
                FoundationPayerResolver,
            )

            # Injected policy/host-db (multi-tenant embedding) override the
            # standalone kestrel.toml / on-disk host.db. See #1649.
            _llm_policy = self._resolve_payer_policy()
            _llm_host_db = await self._payer_host_db(_llm_policy.llm)
            _llm_resolver = FoundationPayerResolver(
                _llm_policy,
                db=self._raw_storage.db if self._raw_storage else None,
                host_db=_llm_host_db,
            )
            _llm_resolved = await _llm_resolver.resolve_for(
                self.did, ResourceClass.LLM
            )
            if not _llm_resolved.enabled:
                # NONE: Phase 3b's _check_policy guard reads this flag.
                self.llm_service.disabled = True
                logging.info(
                    f"PayerPolicy.llm = NONE for agent {self.did[:30]}...; "
                    f"LLMService.disabled = True"
                )
            else:
                # Always try to swap to a per-agent key. use_agent_key
                # returns False if no key is in ServiceKeyStorage —
                # same end result as today's no-key-hash condition,
                # but no longer keyed off the deprecated
                # openrouter_key_hash metadata field. Phase 3c's
                # resolver may have just minted a child key under
                # HOST_MASTER_PROVISIONED policy; this call picks it
                # up. Manually-provisioned agents (via
                # scripts/provision_agent_openrouter.py) also work
                # here because that script writes to the same
                # ServiceKeyStorage.
                try:
                    key_activated = await self.llm_service.use_agent_key(
                        agent_did=self.did,
                        db=self._raw_storage.db,
                        provider="openrouter",
                    )
                    if key_activated:
                        logging.info(
                            f"Agent using own OpenRouter key "
                            f"(agent={self.did[:30]}...)"
                        )
                except (KeyError, ValueError, AttributeError, ConnectionError) as e:
                    logging.warning(
                        f"Could not activate agent OpenRouter key: {e}"
                    )
                except Exception as e:
                    if is_execution_control_error(e):
                        raise
                    logging.warning(
                        f"Could not activate agent OpenRouter key: {e}",
                        exc_info=True,
                    )
        except NotImplementedError:
            # SELF_WALLET / phase-deferred kinds. Re-raise so the
            # operator sees a clear failure rather than a half-init
            # agent.
            raise
        except Exception as e:
            if is_execution_control_error(e):
                raise
            # Fail-closed for known policy/provisioning errors:
            # PayerPolicyError (e.g., HOST_MASTER_PROVISIONED but
            # no master configured) and OpenRouterProvisioningError
            # (rate limited, invalid master, network error during
            # mint) are intentional fail-fast signals. Letting the
            # agent boot on the shared host key would silently
            # violate the policy. Re-raise so init fails loudly.
            _exc_module = type(e).__module__
            _exc_name = type(e).__qualname__
            if (
                _exc_name == "PayerPolicyError"
                or _exc_name == "UnsupportedCombinationError"
                or _exc_name == "PassphraseRequiredError"
                or _exc_name == "DecryptionError"
                or "OpenRouterProvisioning" in _exc_name
            ):
                logging.error(
                    f"PayerPolicy.llm resolution FAILED CLOSED for agent "
                    f"{self.did[:30]}... ({_exc_module}.{_exc_name}): {e}"
                )
                raise
            logging.warning(
                f"PayerPolicy.llm resolution failed for agent "
                f"{self.did[:30]}...: {e}",
                exc_info=True,
            )


    async def _boot_phase_memory_bootstrap_context(self, ctx: BootContext) -> None:
        """Phase 5 — memory system, command handler, context builder/manager, bootstrap service, and model/embedding-preference hydration (corpus profile provider BEFORE any embedding reconcile)."""
        # Initialize memory system (single source of truth for all memory components)
        logging.info("Creating MemorySystem")
        self.memory_system = MemorySystem(
            storage=self._raw_storage,
            agent_id=self.agent_id,
            # Route durable memory graph writes through the privacy-governing
            # facade and gate the consolidator's direct memory_episodes write,
            # so manual / scheduled consolidation can't leak user-derived
            # memory in a volatile privacy mode (#2672).
            privacy_storage=self.storage,
            # Episode repair (#2856) checks the privacy mode and then awaits
            # decryption and several durable writes. Without the same mutex a
            # transition holds, a flip to EPHEMERAL / ISOLATED can land in that
            # gap and the raw memory_episodes write persists regardless.
            transition_lock=self._get_privacy_transition_lock(),
        )
        # Register teardown BEFORE initialize so a failure partway through
        # ``MemorySystem.initialize()`` (which may open stores / start workers)
        # still shuts it down rather than leaking (#2522 P1).
        ctx.on_rollback("memory_system", self._boot_teardown_memory)
        await self.memory_system.initialize()
        # Use MemorySystem's consolidator — it has graph_store for KG episode writing
        self.memory_consolidator = self.memory_system.consolidator
        logging.info("MemorySystem initialized")

        # Initialize command handler and context builder
        logging.info("Creating CommandHandler and ContextBuilder")
        self.command_handler = CommandHandler(self, task_manager=self.task_manager)
        # Derive agent data directory from storage path
        agent_data_dir = str(Path(self.storage_path).parent) if self.storage_path else None
        # STRATEGY.yaml reaches the prompt only as its decision index, which
        # StrategicMemoryFeature renders; features initialized in the phase
        # before this one, so the loader's first load renders it (#4418).
        from kestrel_sovereign.features.strategic_memory.prompt_index import (
            decision_index_section,
        )
        self.context_builder = ContextBuilder(
            self.storage,
            llm_service=self.llm_service,
            consolidator=self.memory_consolidator,
            agent_data_path=agent_data_dir,
            db=self._raw_storage.db,
            agent_id=self.agent_id,
            semantic_inference_profile=self.semantic_inference_profile,
            semantic_inference_limits=self.semantic_inference_limits,
            semantic_maintenance_limits=self.semantic_maintenance_limits,
            semantic_answerability_gate=self.memory_system.retriever.answerability_gate,
            context_clause_registry=(
                self._ensure_feature_contribution_runtime().context_clause_registry
            ),
            rendered_bootstrap_sections=(decision_index_section(self),),
        )
        if self._host_context_clause_registry is not None:
            self.bind_host_context_clause_registry(
                self._host_context_clause_registry
            )
        # Merge DB-backed bootstrap config (bootstrap_add / bootstrap_remove
        # persistence) into the loader before the first system-prompt
        # assembly (#2135, F099). Storage is up here and no prompt has been
        # built yet, so there is no first-prompt ordering regression.
        await self.context_builder.load_bootstrap_db_config()
        await self._load_or_promote_soul_resource(agent_data_dir)

        # Initialize unified context manager (orchestrates all context sources).
        # Model identity derived lazily from llm_service.get_active_model_id().
        # Inject the ContextBuilder we just built — it has bootstrap files
        # (SOUL.md, AGENTS.md, …) loaded with this agent's identity.  If we
        # let ContextManager construct its own, it would have no
        # agent_data_path and its BootstrapLoader would stay empty, so
        # the system prompt sent on every chat turn would contain no
        # identity block.  (That was the original bug this fix addresses.)
        self.context_manager = ContextManager(
            storage=self.storage,
            agent_id=self.agent_id,
            consolidator=self.memory_consolidator,
            memory_retriever=self.memory_system.retriever,
            llm_service=self.llm_service,
            context_builder=self.context_builder,
        )

        # Context stats accumulator for duplicate detection / token attribution.
        # Resets on session change or compaction.
        self.context_stats = ContextStats()

        # Initialize bootstrap service for first-time agent wake-up
        self.bootstrap_service = BootstrapService(
            db=self._raw_storage.db,
            agent_id=self.agent_id,
            agent_name=self._agent_name,
            llm_service=self.llm_service,
            agent_data_path=agent_data_dir,
            storage=self.storage,
            capabilities=sorted(self.features.keys()) if getattr(self, "features", None) else None,
            # Serialize the bootstrap service's direct user-content writes
            # (discovery history, user name, SOUL, description) against
            # concurrent privacy-mode transitions (#2672 review P1 race).
            privacy_transition_lock=self._get_privacy_transition_lock(),
        )
        logging.info("BootstrapService initialized")

        # The host's Sovereign identity record (#4586): read now so its digest,
        # or the reason it verifies nobody, is in the boot log. It verifies a
        # sender only once the Sovereign has been shown it, which this agent
        # records in its own metadata.
        self.sender_identity_resolver = SenderIdentityResolver(
            agent_name=str(self._agent_name or self.agent_id),
            agent_did=str(self.did or self.agent_id),
            storage_path=self.storage_path,
            announcements=AgentMetadataRecordAnnouncements(
                self._raw_storage.db, self.agent_id
            ),
            identity_export_dir=getattr(self, "identity_export_dir", None),
            trust_root_path=getattr(self, "_sovereign_trust_root_path", None),
        )
        await self.sender_identity_resolver.refresh()
        from kestrel_sovereign.lifecycle_checks import warn_stale_bootstrap_pending

        await warn_stale_bootstrap_pending(
            self,
            threshold_seconds=BootstrapService.DEFAULT_PENDING_TIMEOUT_SECONDS,
            context="startup",
        )

        # Load persisted model preference from database, make it agree with
        # the restored privacy mode (#3554), and register persistence callback
        await self._load_model_preference()
        await self._reconcile_privacy_model_mandate()
        self.llm_service.set_preference_persistence_callback(self._persist_model_preference)

        # Wire the corpus dominant-embedding-profile provider (#2366) so auto
        # embedding-model resolution prefers continuity with the DB's
        # existing embedding space over catalog order. This MUST be registered
        # BEFORE any path that reconciles embedding capabilities
        # (``_load_embedding_route`` / ``_load_route_embedding_models`` below
        # both call ``reconcile_embedding_capabilities``): reconcile only
        # writes ``caps["embedding_model"]`` when it is empty, so a reconcile
        # that ran without the corpus provider would latch the catalog-first
        # default and later corpus-aware reconciles could not correct it.
        if hasattr(self.llm_service, "set_corpus_embedding_profile_provider"):
            self.llm_service.set_corpus_embedding_profile_provider(
                self._dominant_embedding_profile
            )

        # Load persisted embedding_route knob and register persistence (#2263)
        await self._load_embedding_route()
        self.llm_service.set_embedding_route_persistence_callback(self._persist_embedding_route)

        # Load persisted per-route embedding_model pins and register
        # persistence (#2337) — the runtime equivalent of the TOML
        # embedding_model/embedding_dim keys, set from the embeddings UI.
        if hasattr(self.llm_service, "set_route_embedding_model_persistence_callback"):
            await self._load_route_embedding_models()
            self.llm_service.set_route_embedding_model_persistence_callback(
                self._persist_route_embedding_models
            )

        # Record the embedding profile the loaded config resolves, so offline
        # tools (`kestrel embeddings reindex` / `verify`) can compare their own
        # resolution against it (#3420). Then compare that profile with the
        # vector column's declared width: a mismatch is an ERROR here and a
        # misconfiguration in /health/detailed, not a discovery on every write
        # (#2913). It never refuses boot; turn writes keep succeeding. Every
        # persisted runtime change to the embedding config runs the same path,
        # and so does every resolution that changes a route's embedding model
        # or width afterwards (clearing a pin leaves the route to be resolved),
        # so the flag follows the profile the agent writes with (#3606).
        if hasattr(self.llm_service, "set_embedding_profile_change_callback"):
            self.llm_service.set_embedding_profile_change_callback(
                self.refresh_active_embedding_profile
            )
        await self.refresh_active_embedding_profile()

        # Cache the features prompt (built once at session start)
        self._cached_features_prompt = self._build_features_prompt_section()

        # Pre-explore features whose descriptors request direct tools
        # from turn one. This keeps startup generic: individual features
        # decide whether they are meta-orchestration / agent-management
        # surfaces that should bypass the first subagent dispatch.
        self._promote_startup_feature_tools()


    async def _boot_phase_periodic_services_readiness(self, ctx: BootContext) -> None:
        """Start periodic services and schedule ready hooks after validation.

        Server-owned agents may defer the hooks until host context publication;
        direct-agent boots run them before this phase returns.
        """
        # Initialize heartbeat system (periodic agent self-checks).
        # Registers the heartbeat source with the dispatcher so its
        # ticks route through the signal pipeline (Phase 3 of #889).
        from kestrel_sovereign.heartbeat import HeartbeatConfig, HeartbeatRunner
        from kestrel_sovereign.signals import RegistrationPolicy
        from kestrel_sovereign.signals.sources.heartbeat import (
            build_heartbeat_registration,
        )

        self._heartbeat_config = HeartbeatConfig.from_config()
        _heartbeat_reg = build_heartbeat_registration(
            interval_seconds=self._heartbeat_config.interval_seconds,
            active_hours_start=self._heartbeat_config.active_hours_start,
            active_hours_end=self._heartbeat_config.active_hours_end,
            timezone_name=self._heartbeat_config.timezone,
        )
        self.signal_registry.register_with_policy(
            _heartbeat_reg, RegistrationPolicy.MANDATORY
        )
        ctx.on_rollback_unheld(
            "heartbeat_source",
            lambda n=_heartbeat_reg.name: self._boot_teardown_signal_sources([n]),
        )
        self.heartbeat_runner = HeartbeatRunner(self, self._heartbeat_config)
        if self._heartbeat_config.enabled:
            await self.heartbeat_runner.start()
            ctx.on_rollback("heartbeat_runner", self._boot_teardown_heartbeat)

        # Host sleep/wake resilience (#1545). The ResumeMonitor watches
        # for a wall-clock-vs-monotonic divergence (a host suspend) and
        # re-anchors the dispatcher before it emits one auditable
        # `system.resumed` ACTION signal. Reconciliation of volatile durable-
        # delivery sidecars must not depend on that signal persisting.
        # The scheduler and heartbeat detect staleness on their own ticks, so
        # they self-heal independently of this signal — the monitor is the
        # observable spine plus the dispatcher's re-anchor trigger.
        from kestrel_sovereign.resume_monitor import (
            ResumeMonitor,
            ResumeMonitorConfig,
        )
        from kestrel_sovereign.signals.sources.system_resumed import (
            SOURCE_NAME as RESUME_SOURCE_NAME,
        )
        from kestrel_sovereign.signals.sources.system_resumed import (
            build_system_resumed_registration,
        )

        async def _resume_action_handler(payload: dict):
            gap = float(payload.get("gap_seconds", 0.0))
            return {"recorded": True, "gap_seconds": gap}

        self.signal_registry.register_with_policy(
            build_system_resumed_registration(handler=_resume_action_handler),
            RegistrationPolicy.MANDATORY,
        )
        ctx.on_rollback_unheld(
            "system_resumed_source",
            lambda n=RESUME_SOURCE_NAME: self._boot_teardown_signal_sources([n]),
        )

        self._resume_monitor_config = ResumeMonitorConfig.from_config()

        async def _on_resume(gap_seconds: float) -> None:
            from kestrel_sdk.signals import Signal, SignalMode, Visibility

            # This cleanup is safety-critical for volatile raw sidecars. A
            # durable persistence failure is reported by dispatch_signal as a
            # failed result rather than raised, so doing it in the ACTION
            # handler would leave expiry timers frozen across a host suspend.
            self.dispatcher.notify_resume(gap_seconds)
            signal = Signal(
                source=RESUME_SOURCE_NAME,
                kind="resumed",
                mode=SignalMode.ACTION,
                payload={"gap_seconds": gap_seconds},
                target_agent=self.did,
                visibility=Visibility.INTERNAL,
            )
            await self.dispatcher.dispatch_signal(signal)

        self.resume_monitor = ResumeMonitor(
            on_resume=_on_resume,
            tick_seconds=self._resume_monitor_config.tick_seconds,
            threshold_seconds=self._resume_monitor_config.threshold_seconds,
            task_factory=self._track_runtime_task,
        )
        if self._resume_monitor_config.enabled:
            await self.resume_monitor.start()
            ctx.on_rollback("resume_monitor", self._boot_teardown_resume)

        # Default schedules are now set up by SchedulerFeature.post_all_features_loaded()


        # C / #1311 durable salvage worker — only starts when the
        # feature flag is enabled (otherwise no-op). Wired here so
        # both ``ContextManager.build_context`` (which schedules
        # summaries on every prune) and the periodic janitor have a
        # live worker to talk to. Without this hook the salvage rows
        # would stay in ``pointer-only`` forever — codex round 1 #3.
        if not self.maintenance_boot and hasattr(self, "context_manager") and self.context_manager:
            try:
                await self.context_manager.start_salvage_worker()
                ctx.on_rollback("salvage_worker", self._boot_teardown_salvage)
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logging.warning(f"failed to start salvage worker: {e}")

        # Reattach the complete spawn mandate and its enforcement (#2137,
        # #3133). initialize() is the single boot path shared by single-agent,
        # multi-agent (AgentManager), and direct-test starts. Keeping the full
        # projection on the child lets AgentManager rebuild parent authority at
        # publication after a restart; registering the restriction hook here
        # still protects every non-manager boot path. Root agents remain a
        # no-op, while an unconstrained child retains its lineage mandate.
        if self.did and self.storage is not None and self.hooks_manager is not None:
            from kestrel_sovereign.spawn.mandate_reload import register_restriction_hook

            _spawn_mandate = self._persisted_spawn_mandate
            if _spawn_mandate is not None:
                # Feature discovery already enforced the durable ceiling above.
                # The constitutional verifier's ``parent_features`` input is
                # this child's *currently loaded* set, so replaying the original
                # ceiling there would classify a legitimately removed optional
                # feature as a new grant and drive the child into Safe Mode.
                # Preserve the complete projection privately for manager
                # authority restoration while exposing the prior audit-safe
                # restriction projection to the runtime verifier/renderer.
                self.spawn_mandate = _replace_dataclass(
                    _spawn_mandate,
                    features_allowed=[],
                )
                register_restriction_hook(self.hooks_manager, _spawn_mandate)

        # Lifecycle hardening (#377): refuse to declare initialization
        # successful when no LLM provider came up. Lives here rather than in
        # the server lifespan so single-agent, multi-agent (AgentManager),
        # and direct-test boot paths all benefit. Runs at the end of
        # initialize() so PayerPolicy has had a chance to set
        # ``llm_service.disabled = True`` (carved out below in the check
        # itself — PayerKind.NONE is a valid no-LLM configuration).
        from kestrel_sovereign.lifecycle_checks import (
            verify_llm_providers_initialized,
            verify_llm_providers_reachable,
        )
        verify_llm_providers_initialized(self.llm_service)
        await verify_llm_providers_reachable(self.llm_service)

        # TaskStore is the authoritative outbox for the two one-shot A2A
        # callbacks. Repair any commit->callback crash gap before starting the
        # consumers: privacy-elided durable rows need the live task envelope
        # presented once before a drainer may claim their marker-only replay.
        if not self.maintenance_boot:
            await self._start_a2a_cognition_runtime()

        # Ready hooks are business startup too; a maintenance generation never
        # completes them, including after its native SafeMode transition.
        await self._run_or_defer_agent_ready_hooks()

    async def _start_a2a_cognition_runtime(self) -> None:
        from kestrel_sovereign.agent.runtime_start import require_runtime_start_allowed

        require_runtime_start_allowed(self)
        await self.reconcile_a2a_cognition_wakes()
        from kestrel_sovereign.signals.sources import a2a_cognition_consumers

        for consumer_id, _source in a2a_cognition_consumers():
            await self.dispatcher.start_durable_cognition_consumer(consumer_id)

    @execution_work_operation
    async def _notify_agent_ready_hooks(self) -> None:
        """Run the best-effort ready-phase hook once services are usable."""

        from kestrel_sovereign.agent.runtime_start import require_runtime_start_allowed

        require_runtime_start_allowed(self)

        for feature in list(self.features.values()):
            ready_hook = getattr(feature, "on_agent_ready", None)
            if ready_hook is None:
                continue
            try:
                await ready_hook(self)
            except (Exception, asyncio.CancelledError) as e:
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )
                if is_execution_control_error(e):
                    raise
                # Ready hooks are explicitly best-effort.  A hook can await a
                # child task that was independently cancelled; on modern
                # Python that outcome is a BaseException and used to cancel
                # the entire deferred-readiness task after host publication.
                # That case leaves this task's cancellation count at zero.
                # Cancellation of the readiness task itself must still
                # propagate so direct-agent initialization remains cancellable.
                readiness_task = asyncio.current_task()
                if (
                    isinstance(e, asyncio.CancelledError)
                    and readiness_task is not None
                    and readiness_task.cancelling()
                ):
                    raise
                logging.warning(
                    "on_agent_ready failed for %s: %s",
                    getattr(feature, "name", type(feature).__name__), e,
                )

    @execution_work_operation
    async def _run_or_defer_agent_ready_hooks(self) -> None:
        """Run ready hooks now, or defer them behind host policy publication."""

        async with self._agent_readiness_lock():
            if self._agent_ready_hooks_completed:
                return
            gate = getattr(self, "_host_context_publication_gate", None)
            if self.maintenance_boot or self._agent_readiness_host_owned or (
                gate is not None and not gate.is_set()
            ):
                self._agent_ready_hooks_deferred = True
                return
            await self._notify_agent_ready_hooks()
            self._agent_ready_hooks_deferred = False
            self._agent_ready_hooks_completed = True

    @property
    def maintenance_boot(self) -> bool:
        """One-way, process-local startup hold; never a durable safety waiver."""
        return getattr(self, "_maintenance_boot", False) is True

    def defer_agent_readiness_to_host(
        self,
        *,
        maintenance: bool = False,
        expected_features: Optional[set[str] | frozenset[str]] = None,
    ) -> None:
        """Transfer the initial ready-hook pass to a publishing host.

        The host must claim this boundary before :meth:`initialize`.  Its
        post-onboarding path later calls
        :meth:`complete_deferred_agent_readiness`; an already-open context gate
        does not weaken that registration boundary.

        ``maintenance=True`` additionally holds resident publication, Core
        inline business startup and participating feature startup. Claim it
        before initialize(). This generation cannot later serve: native
        SafeMode exit does not release the hold, and there is no release API.
        Shutdown it completely and construct a normal generation for serving.
        Features still construct their real contributions; this is not a
        reduced-feature boot or a sandbox for arbitrary third-party code.
        To certify lifecycle repair, bind the COMPLETE expected feature-name
        inventory here (mandatory features are included automatically). It is
        copied/frozen before boot. An unspecified inventory permits diagnostic
        maintenance boot, but can never certify feature-lifecycle repair.
        """

        if type(maintenance) is not bool:
            raise TypeError("maintenance must be a boolean")
        if expected_features is not None and not maintenance:
            raise ValueError("expected_features requires maintenance boot")
        if maintenance and self._boot_state is not BootPhaseState.NOT_STARTED:
            raise RuntimeError("maintenance must be claimed before initialize()")
        expected = None
        if expected_features is not None:
            if not isinstance(expected_features, (set, frozenset)) or not expected_features:
                raise ValueError("expected_features must be a nonempty set of feature names")
            if any(type(name) is not str or not name.isidentifier() for name in expected_features):
                raise ValueError("expected_features contains an invalid feature name")
            from kestrel_sovereign.multi_agent.config import MANDATORY_FEATURES

            expected = frozenset(expected_features) | frozenset(MANDATORY_FEATURES)
        if maintenance and self.maintenance_boot and expected != self._maintenance_expected_features:
            raise RuntimeError("maintenance feature inventory cannot be replaced")

        if self._agent_ready_hooks_completed:
            raise RuntimeError(
                "cannot transfer agent readiness after ready hooks completed"
            )
        self._agent_readiness_host_owned = True
        if maintenance:
            self._maintenance_expected_features = expected
            self._maintenance_boot = True

    @execution_work_operation
    async def complete_deferred_agent_readiness(self) -> None:
        """Complete the server-deferred ready hooks after host publication."""

        from kestrel_sovereign.agent.runtime_start import require_runtime_start_allowed

        require_runtime_start_allowed(self)

        async with self._agent_readiness_lock():
            if not bool(getattr(self, "_agent_ready_hooks_deferred", False)):
                return
            gate = getattr(self, "_host_context_publication_gate", None)
            if gate is not None and not gate.is_set():
                raise RuntimeError(
                    "cannot complete agent readiness before host context publication"
                )
            await self._notify_agent_ready_hooks()
            self._agent_ready_hooks_deferred = False
            self._agent_ready_hooks_completed = True
            self._agent_readiness_host_owned = False

    def _agent_readiness_lock(self) -> asyncio.Lock:
        """Return the per-agent exactly-once ready-hook completion mutex."""

        lock = getattr(self, "_deferred_agent_readiness_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._deferred_agent_readiness_lock = lock
        if not isinstance(lock, asyncio.Lock):
            raise TypeError("deferred agent readiness lock has an invalid type")
        return lock

    # ------------------------------------------------------------------
    # Boot rollback teardown helpers (#2522)
    #
    # Each releases exactly ONE resource a boot phase acquired and is
    # registered via ``ctx.on_rollback`` at the moment of acquisition, so the
    # BootContext can unwind them in reverse (LIFO) order on any phase failure.
    # Each reports what it did (#3522): the outcome its owner's close returned
    # (``RELEASED`` when the close returns anything else), ``RETAINED`` when it
    # kept the resource, and an exception when the close failed. The agent's
    # custody believes ``RELEASED`` only from an owner that reports a failed
    # close truthfully, so the resource, and the serving record with it,
    # stays held otherwise. A durable dispatcher and the TaskManager are the
    # deliberate exceptions to eager handle clearing: a TaskManager whose
    # close failed keeps its handle for shutdown to retry (#3558), and a
    # dispatcher whose owner release failed, or is still fenced by live
    # cognition, keeps its handle, and storage stays open beneath it. A
    # fenced release hands storage close to the agent-owned continuation
    # shutdown uses; a failed one leaves both for a later lifecycle shutdown
    # to retry. The rollback driver logs failures and continues with
    # independent resources.
    # ------------------------------------------------------------------
    async def _boot_teardown_llm(self) -> ReleaseOutcome:
        """Join the original provider owners before retiring borrowed storage."""
        if getattr(self, "dispatcher", None) is not None:
            return ReleaseOutcome.RETAINED
        service = getattr(self, "llm_service", None)
        if service is None or not callable(getattr(service, "close", None)):
            return ReleaseOutcome.RELEASED
        from kestrel_sovereign.llm.service import LLMService as NativeLLMService
        if isinstance(service, NativeLLMService):
            from kestrel_sovereign.execution_custody import current_execution_custody
            from kestrel_sovereign.llm.lifecycle import retire_unpublished_llm
            await retire_unpublished_llm(
                vars(self).setdefault("_boot_llm_retirement_owners", {}),
                "llm_service", service, current_execution_custody(self),
                join_native=True,
            )
            return ReleaseOutcome.RELEASED
        # Non-native injected services still own one joined close and must
        # report RETAINED/UNKNOWN truthfully rather than losing their result.
        from kestrel_sovereign._async_ownership import (
            await_owned_task,
            raise_owned_outcome,
        )
        task = vars(self).get("_boot_llm_close_task")
        if task is None:
            task = asyncio.create_task(service.close(), name="boot:llm-close")
            self._boot_llm_close_task = task
        outcome = await await_owned_task(task)
        return reported_outcome(raise_owned_outcome(outcome, operation="boot LLM close"))

    async def _boot_teardown_storage(self) -> ReleaseOutcome:
        """Close the primary DB connection and drop the privacy layer."""
        if self._resource_custody().is_held("task_manager"):
            # Native stores and executions borrow this primary connection.
            # A failed manager close must retain both handles until its retry
            # has joined every execution and released every borrowed service.
            logging.getLogger(__name__).error("boot rollback: retaining storage until native task-manager teardown completes")
            return ReleaseOutcome.RETAINED
        # Dispatcher teardown owns a runtime-owner release against this very
        # backend.  If that release has not finished, retaining both handles
        # is the only safe rollback state: closing here would strand a live
        # owner or let its completion touch a closed SQLite worker.
        if getattr(self, "dispatcher", None) is not None:
            if getattr(self, "_durable_shutdown_continuation", None) is not None:
                logging.warning(
                    "boot rollback: leaving storage to the durable shutdown "
                    "continuation, which closes it once the dispatcher's "
                    "owner release finishes"
                )
            else:
                logging.error(
                    "boot rollback: retaining storage because durable "
                    "dispatcher teardown is still incomplete"
                )
            return ReleaseOutcome.RETAINED
        custody = self._resource_custody()
        if custody.is_held("llm_service"):
            llm_outcome = await self._boot_teardown_llm()
            # The serving-record audit remains conservative for uncertified
            # owners. Its UNKNOWN does not undo this native owner's physical
            # writer/provider join; storage may retire only after that join.
            custody.settle("llm_service", llm_outcome)
            if llm_outcome is not ReleaseOutcome.RELEASED:
                return ReleaseOutcome.RETAINED
        outcome = await self._close_primary_storage(self._raw_storage)
        if outcome is not ReleaseOutcome.RELEASED:
            return outcome
        self._raw_storage = None
        self.storage = None
        self.privacy_agent = None
        return ReleaseOutcome.RELEASED

    async def _join_primary_storage_borrowers(self) -> None:
        """Original native borrower retirement precedes every storage phase."""
        custody = self._resource_custody()
        if custody.is_held("native_mcp_server"):
            # close() observes its ONE retained operation, including unknown
            # admission debt. Never treat a missing Task as a fresh attempt or
            # replace the original control receipt with a generic refusal.
            await custody.release("native_mcp_server", self._close_native_mcp_publication)
        if custody.is_held("native_mcp_server") or custody.is_held("task_manager"):
            self._raise_shutdown_control(control_only=True)
            raise RuntimeError("Original native storage borrower retirement is incomplete")

    async def _preclose_primary_storage(self, preclose) -> ReleaseOutcome:
        """Dispose cached storage resources only after original native borrowers."""
        await self._join_primary_storage_borrowers()
        return reported_outcome(await preclose())

    async def _close_primary_storage(self, storage) -> ReleaseOutcome:
        """One physical primary-close boundary for rollback and both shutdowns."""
        await self._join_primary_storage_borrowers()
        closed = ReleaseOutcome.RELEASED
        if storage is not None and hasattr(storage, "close"):
            closed = reported_outcome(await storage.close())
        if closed is ReleaseOutcome.RELEASED:
            await self._retire_tool_effect_store()
        return closed

    async def _retire_tool_effect_store(self) -> None:
        """Drop the borrower only after the primary storage owner retires."""
        journal = getattr(self, "tool_effect_store", None)
        if journal is not None:
            await journal.close()
            if self.tool_effect_store is journal:
                self.tool_effect_store = None

    async def _boot_teardown_background_tasks(self) -> ReleaseOutcome:
        """Cancel agent-owned background work and reap it, within one bound."""
        tasks = set(getattr(self, "_background_tasks", ()))
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            _done, pending = await asyncio.wait(
                tasks, timeout=KESTREL_FEATURE_SHUTDOWN_TIMEOUT_S
            )
            if pending:
                logging.warning(
                    "boot rollback: %d background task(s) still running after "
                    "cancellation",
                    len(pending),
                )
                return ReleaseOutcome.RETAINED
        return ReleaseOutcome.RELEASED

    def _native_mcp_publication_owner(self):
        """Resolve one original server owner without manufacturing retirement ACKs."""
        publication = vars(self).get("_native_mcp_publication")
        if publication is None:
            if self._resource_custody().is_held("native_mcp_server"):
                raise RuntimeError("Original native MCP retirement owner is unavailable")
            return None
        from kestrel_sovereign.mcp_server.publication import NativeMCPPublication

        if not isinstance(publication, NativeMCPPublication) or publication.agent is not self:
            raise TypeError("Original native MCP publication owner required")
        return publication

    def _withdraw_native_mcp_publication(self):
        """The guarded shutdown step resolves and fences its original owner."""
        publication = self._native_mcp_publication_owner()
        if publication is not None:
            publication.withdraw()

    async def _close_native_mcp_publication(self):
        """Join the host's original SDK lifetime before releasing borrowed SQL."""
        publication = self._native_mcp_publication_owner()
        return (await publication.close()) if publication is not None else ReleaseOutcome.RELEASED

    async def _close_native_task_manager(self, manager):
        """Join standalone publication readers before releasing their primary store."""
        authority = getattr(self, "_native_a2a_runtime_authority", None)
        if authority is not None:
            from kestrel_sovereign.a2a.native_standalone import (
                SingleAgentNativeAuthority,
            )

            if not isinstance(authority, SingleAgentNativeAuthority):
                raise TypeError("Native runtime publication requires its original authority owner")
            if authority.recipient is not self or authority.manager is not manager:
                raise ValueError("Native publication retirement belongs to another runtime or task manager")
            await authority.close()
        return await manager.close()

    async def _boot_teardown_task_manager(self) -> ReleaseOutcome:
        """Close the A2A TaskManager stores.

        The handle is dropped only once the close is confirmed. A close that
        raised or kept a store leaves the manager in place, so shutdown
        retries it (#3558).
        """
        tm = self.task_manager
        if tm is None or not hasattr(tm, "close"):
            self.task_manager = None
            return ReleaseOutcome.RELEASED
        outcome = reported_outcome(await self._close_native_task_manager(tm))
        if outcome is ReleaseOutcome.RELEASED and self.task_manager is tm:
            self.task_manager = None
        return outcome

    async def _boot_teardown_sync_service(self) -> ReleaseOutcome:
        """Stop the background sync worker."""
        svc = self._sync_service
        self._sync_service = None
        if svc is not None and getattr(svc, "is_running", False):
            return reported_outcome(await svc.stop())
        return ReleaseOutcome.RELEASED

    async def _boot_teardown_dispatcher(self) -> ReleaseOutcome:
        """Stop durable dispatcher liveness before its storage is released."""
        dispatcher = getattr(self, "dispatcher", None)
        if dispatcher is None:
            return ReleaseOutcome.RELEASED

        cancelled = False
        retried_failure = False
        while True:
            try:
                delivered = await dispatcher.shutdown_durable_delivery()
                break
            except asyncio.CancelledError as failure:
                if is_execution_control_error(failure):
                    raise
                # BootContext guarantees a complete rollback, but this
                # particular step owns the dispatcher-to-storage ordering.
                # Do not let repeated cancellation leave its owner release
                # alive while the next rollback action closes SQLite.
                cancelled = True
                continue
            except Exception as failure:
                if is_execution_control_error(failure):
                    raise
                if retried_failure:
                    raise
                # Durable teardown is intentionally retryable.  A failure can
                # land after an owner-release transaction has reached the
                # driver, so retry the dispatcher-owned completion before
                # deciding rollback is unsafe. A persistent failure leaves
                # ``self.dispatcher`` intact, which keeps storage owned and
                # open for a later lifecycle shutdown.
                retried_failure = True
                logging.warning(
                    "boot rollback: durable dispatcher teardown failed; retrying "
                    "before storage release",
                    exc_info=True,
                )

        outcome = _dispatcher_release_outcome(delivered)
        fenced = bool(getattr(dispatcher, "durable_shutdown_owner_fenced", False))
        if outcome is ReleaseOutcome.RELEASED and not fenced:
            # Only a released dispatcher may lose its public handle. The
            # following storage rollback can now close the shared backend.
            self.dispatcher = None
        elif delivered is False or fenced:
            # Live cognition still fences its delivery, so the owner is
            # released later by the dispatcher's own task (#3522). Keep the
            # handle: storage rollback then keeps the shared backend open
            # beneath it, and a later shutdown finds the owner to join. The
            # agent-owned continuation shutdown uses joins that release and
            # only then closes storage; ``wait_for_shutdown_completion`` joins
            # the continuation.
            await self._ensure_durable_shutdown_continuation(dispatcher)
            outcome = ReleaseOutcome.RETAINED
        if cancelled:
            raise asyncio.CancelledError()
        return outcome

    async def _boot_teardown_features(self) -> ReleaseOutcome:
        """Reverse every feature registration made before the failure, LIFO.

        Delegates to the canonical per-feature teardown
        (:meth:`_unregister_feature_runtime`) so boot rollback removes exactly
        what runtime disable does — hooks, A2A TaskManager registrations,
        dynamic tools, owned signal sources, AND wait providers — rather than a
        subset. The old rollback called only ``feature.shutdown()``, leaving a
        rolled-back feature's hooks and ``task:``/``talon:`` wait providers
        registered on a dead agent (kestrel-sovereign#2522). Each feature is
        guarded so one stubborn teardown can't strand the rest. Each feature's
        own custody is settled by that teardown (#3522), and a feature whose
        teardown failed, by raising or by reporting anything but ``RELEASED``,
        stays in ``self.features``, so a later shutdown retries it.

        It also retries every feature whose earlier teardown failed and that
        is no longer, or never was, in ``self.features``: one whose
        registration failed (:meth:`_shutdown_failed_feature`), or whose
        unload did. Those stay in the unreleased-feature registry until a
        teardown of them succeeds.

        Returns:
            ``RETAINED`` when any feature's teardown failed, else ``RELEASED``.
        """
        self._post_all_features_loaded_complete = False
        loaded = list(self.features.items())
        unloaded = self._unreleased_features_not_loaded()
        failed: list = []
        control_errors: list[BaseException] = []
        for name, feature in [*reversed(unloaded), *reversed(loaded)]:
            label = name or type(feature).__name__
            try:
                reported = reported_outcome(
                    await self._unregister_feature_runtime(feature)
                )
            except BaseException as exc:  # finish every independent feature
                if is_execution_control_error(exc) or not isinstance(exc, Exception):
                    control_errors.append(exc)
                logging.warning(
                    "boot rollback: feature '%s' teardown failed: %s",
                    label,
                    exc,
                )
                failed.append(feature)
                continue
            if reported is not ReleaseOutcome.RELEASED:
                logging.warning(
                    "boot rollback: feature '%s' teardown reported %s",
                    label,
                    reported.value,
                )
                failed.append(feature)
        self.features = {
            name: feature
            for name, feature in loaded
            if any(feature is held for held in failed)
        }
        if control_errors:
            terminal = execution_terminal_error(*control_errors)
            assert terminal is not None
            raise terminal
        return ReleaseOutcome.RETAINED if failed else ReleaseOutcome.RELEASED

    async def _boot_teardown_memory(self) -> ReleaseOutcome:
        """Shut down the memory system."""
        ms = getattr(self, "memory_system", None)
        self.memory_system = None
        if ms is not None and hasattr(ms, "shutdown"):
            return reported_outcome(await ms.shutdown())
        return ReleaseOutcome.RELEASED

    async def _boot_teardown_salvage(self) -> ReleaseOutcome:
        """Drain and stop the context-manager salvage worker."""
        cm = getattr(self, "context_manager", None)
        if cm is not None and hasattr(cm, "stop_salvage_worker"):
            return reported_outcome(await cm.stop_salvage_worker())
        return ReleaseOutcome.RELEASED

    async def _boot_teardown_heartbeat(self) -> ReleaseOutcome:
        """Stop the heartbeat runner."""
        hb = getattr(self, "heartbeat_runner", None)
        if hb is not None and hasattr(hb, "stop"):
            return reported_outcome(await hb.stop())
        return ReleaseOutcome.RELEASED

    async def _boot_teardown_resume(self) -> ReleaseOutcome:
        """Stop the resume monitor."""
        rm = getattr(self, "resume_monitor", None)
        if rm is not None and hasattr(rm, "stop"):
            return reported_outcome(await rm.stop())
        return ReleaseOutcome.RELEASED

    async def _boot_teardown_signal_sources(self, names: list[str]) -> ReleaseOutcome:
        """Unregister the named signal sources (registry rollback).

        Async so it composes with the ``await``-based rollback driver even
        though ``unregister`` itself is synchronous. The registrations live
        only in this agent's registry, so custody does not hold them; the
        outcome reports any that could not be unregistered.
        """
        reg = getattr(self, "signal_registry", None)
        if reg is None:
            return ReleaseOutcome.RELEASED
        outcome = ReleaseOutcome.RELEASED
        for name in names:
            try:
                reg.unregister(name)
            except Exception as exc:  # noqa: BLE001 - best-effort teardown
                logging.warning(
                    "boot rollback: could not unregister source '%s': %s",
                    name,
                    exc,
                )
                outcome = ReleaseOutcome.RETAINED
        return outcome

    @property
    def privacy_mode(self) -> PrivacyMode:
        """Get current privacy mode."""
        return self._privacy_mode

    @property
    def privacy_config(self):
        """Live PrivacyConfig for this agent, or ``None`` before ``initialize()``.

        ComputerUseFeature._privacy_allows reads ``self.agent.privacy_config``
        — without this delegation it would always see ``None`` and gate-1 would
        always deny, even with ``[privacy] computer_access = true`` set (#956).
        """
        privacy_agent = getattr(self, "privacy_agent", None)
        if privacy_agent is None:
            return None
        return privacy_agent.privacy_config

    async def _initialize_tool_effect_store(self) -> None:
        """Open the original journal only under an installed persistent policy.

        Boot and privacy transitions share this boundary. A volatile boot
        opens no journal; returning to persistence must open the same durable
        envelope before the transition can report success.
        """
        from kestrel_sovereign.tool_effect_store import ToolEffectStore

        async with self._get_durable_persistence_gate().exclusive():
            privacy = self.privacy_config
            if privacy is None:
                raise RuntimeError("Tool effect journal requires initialized privacy policy")
            if not privacy.allows_persistent_storage():
                return
            journal = self.tool_effect_store
            if journal is not None:
                if not journal.initialized or journal.database is not self._raw_storage.db:
                    raise RuntimeError("Original tool effect journal is unavailable")
                return
            journal = ToolEffectStore(self._raw_storage.db, scope=NativeRecipientScope(self.did))
            # Failed initialization cannot publish a replacement or discard
            # the original envelope and the evidence that prevents replay.
            await journal.initialize()
            self.tool_effect_store = journal

    def _get_privacy_transition_lock(self) -> ReentrantTransitionLock:
        """Return the lock that serializes privacy transitions with active turns.

        Task-reentrant (#2672 review P1): a turn holds it across the whole turn —
        the streamed path since #2672, the non-streaming path since #3310 — so a
        durable-identity write dispatched as a tool inside that turn must be able
        to re-enter its own task's lock rather than deadlock on it.
        """
        lock = getattr(self, "_privacy_transition_lock", None)
        if lock is None:
            lock = ReentrantTransitionLock()
            self._privacy_transition_lock = lock
        return lock

    def _get_durable_persistence_gate(self) -> DurablePersistenceGate:
        """Return the gate between durable signal persistence and a privacy flip.

        ``SignalDispatcher`` holds it shared around a signal's privacy
        projection and durable commit; ``privacy_transition()`` holds it
        exclusive after CONVERSATION and the privacy-transition lock (#3316).
        """
        gate = getattr(self, "_durable_persistence_gate", None)
        if gate is None:
            gate = DurablePersistenceGate()
            self._durable_persistence_gate = gate
        return gate

    def _get_privacy_policy_epoch(self) -> str:
        """Name the privacy policy in force, as ``<mode>:<instance>:<epoch>``.

        ``SignalDispatcher`` reads it under the durable persistence gate and
        records it in each event's ingress trust receipt (#3484). The epoch
        advances only while a transition holds that gate exclusive, so a
        persist cannot pair one policy's mode with another's epoch.
        """
        instance = getattr(self, "_privacy_policy_instance", None)
        if instance is None:
            instance = uuid4().hex
            self._privacy_policy_instance = instance
        epoch = getattr(self, "_privacy_policy_epoch", 0)
        return f"{self._privacy_mode.value}:{instance}:{epoch}"

    @property
    def workflow_await_signal_privacy_transition_lock(
        self,
    ) -> DurablePersistenceGateSharedLock:
        """The lock Workflows holds around an ``await_signal`` privacy check.

        Workflows enters it around "privacy check, then matcher/CAS" and needs
        one guarantee: no privacy transition completes while it is held. This
        is the durable persistence gate held SHARED, which
        ``privacy_transition()`` takes exclusive (#3484). It is deliberately
        not the privacy-transition lock: every turn holds that lock for its
        whole body, so workflow wait processing would queue behind every turn
        (the #3316 stall).
        """
        return self._get_durable_persistence_gate().shared_lock()

    async def workflow_await_signal_event_trust_verifier(
        self, delivery: Any
    ) -> Optional[dict[str, Any]]:
        """Return ``delivery``'s immutable ingress trust receipt, or ``None``.

        The receipt was written by the dispatcher in the same transaction as
        the event (#3484). It is returned only when it exists, is internally
        consistent, and names the delivery's own ``event_id``, ``agent_id``,
        ``source`` and ``source_sequence``. Anything else, including an event
        committed before receipts existed, verifies as ``None``.
        """
        dispatcher = getattr(self, "dispatcher", None)
        if dispatcher is None:
            return None
        return await dispatcher.verify_durable_ingress_trust_receipt(delivery)

    @staticmethod
    def _evaluate_pre_turn_guard(guard) -> None:
        """Run a source's pre-turn admission. Refusal raises; admission returns.

        Called by ``process_input`` as the first operation inside the turn's
        CONVERSATION -> privacy-transition span (#3310). The caller must hold
        that span: the guard's whole value is that nothing can invalidate its
        answer before the prompt is consumed, and outside the mutex a privacy
        transition can land in any later ``await``.

        Three outcomes, all deliberate:

        * ``None`` → admitted, and the turn proceeds.
        * a string → refused. Raises :class:`PreTurnRefusal`, which the
          dispatcher maps to ``Status.DROPPED_VALIDATION``: a policy decision,
          recorded as a non-success occurrence with no turn behind it.
        * an awaitable → contract violation. The guard is synchronous by
          contract precisely so it cannot reintroduce a suspension point into
          this region; an async one is a ``TypeError``, which fails the
          dispatch closed rather than running the turn unadmitted. The registry
          rejects a coroutine *function* at registration time, so reaching here
          means a plain callable returned an awaitable.

        A guard that raises anything else is left to propagate. That is a bug
        in the guard, not a refusal, and the dispatcher records it as FAILED
        with the traceback rather than a laundered policy string.
        """
        if guard is None:
            return
        verdict = guard()
        if inspect.isawaitable(verdict):
            if inspect.iscoroutine(verdict):
                # Close it explicitly: an un-awaited coroutine would otherwise
                # surface as an unrelated RuntimeWarning at GC time.
                verdict.close()
            raise TypeError(
                "pre_turn_guard must be synchronous; it returned "
                f"{type(verdict).__name__}. It runs inside the turn's "
                "privacy-transition span, which must contain no suspension "
                "point before the prompt is consumed."
            )
        if verdict is None:
            return
        from kestrel_sovereign.signals.pre_turn_guard import PreTurnRefusal

        raise PreTurnRefusal(str(verdict) or "pre_turn_guard refused the turn")

    async def set_privacy_mode(self, mode: PrivacyMode) -> str:
        """Change privacy mode and return the user-facing status message."""
        result = await self.set_privacy_mode_with_effects(mode)
        return result.message

    async def set_privacy_mode_with_effects(self, mode: PrivacyMode) -> PrivacyTransitionResult:
        """
        Change the privacy mode.

        This updates both the storage wrapper and the privacy agent.
        Note: Changing to a more restrictive mode does NOT delete existing data.
        """
        async with self.privacy_transition():
            result = await self._set_privacy_mode_with_effects_locked(mode)
        if result.applied:
            result = await self._renegotiate_email_cursor_privacy(result)
        return result

    async def _renegotiate_email_cursor_privacy(
        self, result: PrivacyTransitionResult
    ) -> PrivacyTransitionResult:
        from kestrel_sovereign.features.isolated_runtime import ProxyFeature

        # Reload can drain channel traffic whose admission takes the shared
        # persistence gate. Renegotiate after releasing the exclusive gate.
        features = tuple(
            feature for feature in self.features.values()
            if isinstance(feature, ProxyFeature) and feature._is_email_runtime()
        )
        if not features:
            return result

        async def renegotiate() -> PrivacyTransitionResult:
            failures = []
            for feature in features:
                try:
                    await feature.renegotiate_email_cursor_privacy()
                except Exception as error:
                    if is_execution_control_error(error):
                        raise
                    failures.append(feature.name)
                    logging.warning("Email restart failed after applying privacy mode for %s", feature.name)
            if failures:
                return _replace_dataclass(
                    result,
                    email_restart_failures=tuple(failures),
                    message=(
                        f"{result.message} Email restart failed for {', '.join(failures)}. "
                        "Retry setting the active privacy mode to restart email."
                    ),
                )
            return result

        owner = self._track_background_task(renegotiate(), name="privacy-email-renegotiation")
        return await asyncio.shield(owner)

    async def confirm_privacy_transition(self) -> PrivacyTransitionResult:
        """Apply a privacy transition previously staged as pending confirmation.

        The counterpart to a ``requires_confirmation`` result from
        :meth:`set_privacy_mode_with_effects`. Acquires the transition lock
        (same order as every other privacy path — CONVERSATION before the
        transition lock, so no deadlock) and applies the staged mode atomically
        across all three state holders. A no-op (with an explanatory message) if
        nothing is pending.
        """
        async with self.privacy_transition():
            mode = getattr(self, "_pending_privacy_transition", None)
            if mode is None:
                return PrivacyTransitionResult(
                    message="No pending privacy-mode change to confirm.",
                    allows_cloud_llm=privacy_mode_to_config(self._privacy_mode).allows_cloud_llm(),
                    mode=self._privacy_mode,
                )
            self._pending_privacy_transition = None
            result = await self._apply_privacy_mode_locked(mode)
            result = _replace_dataclass(result, mode=self._privacy_mode)
            if result.retryable_conflict:
                # Keep the consented target staged. Retrying confirmation after
                # the active fact finishes must apply that same target, not
                # silently become a "nothing pending" no-op.
                self._pending_privacy_transition = mode
        if result.applied:
            result = await self._renegotiate_email_cursor_privacy(result)
        return result

    async def cancel_privacy_transition(self) -> PrivacyTransitionResult:
        """Discard a privacy transition previously staged as pending confirmation.

        The counterpart to declining a ``requires_confirmation`` result: the
        staged (data-destructive) mode is dropped so a later
        :meth:`confirm_privacy_transition` — from another tab, the
        ``!confirm-privacy-mode`` command, etc. — can't apply a change the user
        declined. A no-op (with an explanatory message) if nothing is pending.
        Nothing else is mutated; the agent stays in its current mode.
        """
        async with self.privacy_transition():
            had_pending = getattr(self, "_pending_privacy_transition", None) is not None
            self._pending_privacy_transition = None
            return PrivacyTransitionResult(
                message=(
                    "Pending privacy-mode change discarded."
                    if had_pending
                    else "No pending privacy-mode change to cancel."
                ),
                allows_cloud_llm=privacy_mode_to_config(self._privacy_mode).allows_cloud_llm(),
            )

    async def _set_privacy_mode_with_effects_locked(self, mode: PrivacyMode) -> PrivacyTransitionResult:
        """Evaluate a privacy-mode transition, then apply it (or stage it).

        The privacy agent is the single decision point and is consulted BEFORE
        any state holder changes. A data-destructive transition is staged as
        pending and returned with ``requires_confirmation=True`` — nothing flips
        until :meth:`confirm_privacy_transition`. Every other transition applies
        atomically. This is what prevents the split-state bug where the agent /
        wrapper flipped while the privacy agent stayed behind.
        """
        decision = self.privacy_agent.evaluate_transition(mode)
        if decision.requires_confirmation:
            self._pending_privacy_transition = mode
            return PrivacyTransitionResult(
                message=decision.warning,
                allows_cloud_llm=privacy_mode_to_config(self._privacy_mode).allows_cloud_llm(),
                requires_confirmation=True,
                pending_mode=mode.value,
            )
        # A non-destructive change supersedes any previously-staged pending one.
        self._pending_privacy_transition = None
        return await self._apply_privacy_mode_locked(mode)

    async def _apply_privacy_mode_locked(self, mode: PrivacyMode) -> PrivacyTransitionResult:
        """Atomically apply a privacy-mode transition to all state holders.

        Caller holds the transition lock and has already cleared the
        confirmation gate. Flips agent mode, storage wrapper, and privacy agent
        together, then applies model/voice side effects.

        The mode is durable (#3554), and persisted before anything changes:
        the pending record, the model mandate the new mode implies, then the
        settled record. Only then do the state holders flip and the mandate
        take effect. If a write fails the transition is refused, the agent
        stays in its current mode, and the record it started from is put
        back. A process that stops in between leaves the pending record, and a
        restart resumes in the more restrictive of its two modes.

        What a transition records starts from the more restrictive of the
        live state and the state the record would restore, which differ only
        after a write failed (see ``kestrel_sovereign.agent.privacy_state``).
        A record it cannot read refuses it: an unreadable record never stands
        for one with no saved mandate. Its model side is planned from the live
        mode, whose mandate is the one in force.

        Planning, persisting and installing the mandate is one
        :meth:`LLMService.mandate_change`, so a model selection
        (``/api/model/set``) neither lands between the transition's writes nor
        has its own write overtaken by them.
        """
        from kestrel_sovereign.signals.dispatcher import SignalDispatcher

        dispatcher = getattr(self, "dispatcher", None)
        if (
            (self._privacy_mode is PrivacyMode.NORMAL) != (mode is PrivacyMode.NORMAL)
            and isinstance(dispatcher, SignalDispatcher)
            and await dispatcher.email_routing_change_blocked()
        ):
            return PrivacyTransitionResult(
                message="Resolve outstanding email dispatches before retrying the privacy mode change.",
                allows_cloud_llm=privacy_mode_to_config(self._privacy_mode).allows_cloud_llm(),
                retryable_conflict=True,
            )
        # The persistence gate is already exclusive: earlier private sends have
        # settled. Erase App associations before installing another policy. A
        # refused transition leaves them withdrawn; native tools are not replayed.
        if mode != self._privacy_mode:
            self._withdraw_mcp_apps_for_privacy_transition()
            self._withdraw_mcp_oauth_for_privacy_transition()

        previous_mode = self._privacy_mode
        previous_config = privacy_mode_to_config(previous_mode)
        config = privacy_mode_to_config(mode)
        # Reflection runs under the outgoing policy and can persist the raw
        # response or a timeout. Both policies must permit those effects.
        consent = self.features.get("ConsentFeature") if hasattr(self, 'features') else None
        if consent and all(
            policy.allows_cloud_llm() and policy.storage == "full"
            for policy in (previous_config, config)
        ):
            try:
                await consent.request_consent(
                    "privacy_mode_change",
                    {"from": previous_mode.value, "to": mode.value},
                )
            except Exception as e:
                logging.debug(f"Consent request failed (non-blocking): {e}")

        # EPHEMERAL hard-purge defense-in-depth (#767). When leaving
        # EPHEMERAL we close the session — and an EPHEMERAL session is
        # contractually "no trace." If a write somehow reached storage
        # during the session anyway, scrub it now via the hard-purge
        # primitives and write an audit entry so the operator finds out.
        leaving_ephemeral = (
            self._privacy_mode == PrivacyMode.EPHEMERAL
            and mode != PrivacyMode.EPHEMERAL
        )
        if leaving_ephemeral:
            report = await self._purge_ephemeral_leaks(
                reason=f"ephemeral-mode-exit-to-{mode.value}",
            )
            if report.required_sweep_failed:
                # Fail closed (#2673): a required content sweep could not certify
                # "no trace", so we must NOT claim a successful exit to a less
                # restrictive mode. Stay in EPHEMERAL (the safe, more restrictive
                # state) and return an explicit not-applied result — the agent
                # cannot report success. The failure was already audited by
                # _purge_ephemeral_leaks. Resolve the storage error and retry.
                logging.error(
                    "Refusing EPHEMERAL exit to %s: required purge sweep(s) "
                    "failed (%s); staying in EPHEMERAL",
                    mode.value,
                    [r.store for r in report.failed_stores],
                )
                return PrivacyTransitionResult(
                    message=(
                        "Privacy mode change refused: the EPHEMERAL no-trace "
                        "purge could not be certified (a required storage sweep "
                        "failed). Staying in EPHEMERAL; resolve the storage "
                        "error and retry."
                    ),
                    allows_cloud_llm=previous_config.allows_cloud_llm(),
                    applied=False,
                    purge_failed=True,
                )

        # One mandate change, from planning through persistence to install: a
        # model selection waits for it, and it waits for one in progress, so
        # neither lands between the other's writes.
        async with self._model_mandate_change():
            recorded = await self._recorded_privacy_state()
            if recorded is None:
                return PrivacyTransitionResult(
                    message=PRIVACY_STATE_UNRECORDED_MESSAGE,
                    allows_cloud_llm=previous_config.allows_cloud_llm(),
                    applied=False,
                    persistence_failed=True,
                )
            origin = transition_origin(
                previous_mode,
                getattr(self, "_privacy_saved_preference", None),
                recorded,
            )
            plan = self._plan_privacy_model_state(
                config, previous_config, origin.saved_preference
            )
            # Persist before mutating: nothing below changes until the
            # transition and the mandate it implies are both recorded.
            pending = PrivacyState(
                mode=mode,
                saved_preference=(
                    plan.saved if plan.saved is not None else origin.saved_preference
                ),
                transition_from=origin.mode,
            )
            refusal = await self._persist_privacy_transition(
                mode, origin, pending, plan
            )
            if refusal is not None:
                return PrivacyTransitionResult(
                    message=refusal,
                    allows_cloud_llm=previous_config.allows_cloud_llm(),
                    applied=False,
                    persistence_failed=True,
                )

            # The storage wrapper owns the linearization guard against durable
            # explicit-fact operations.  Ask it first: if a fact operation is
            # in flight, the transition is refused without leaving the agent
            # and its privacy policy in a split state.
            try:
                self.storage.set_privacy_mode(mode)
            except PrivacyViolationError:
                # Nothing flipped, but the transition is already recorded: put
                # back the state it started from.
                note = await self._roll_back_privacy_record(
                    origin,
                    pending,
                    left=PrivacyState(mode=mode, saved_preference=plan.saved),
                )
                return PrivacyTransitionResult(
                    message=PRIVACY_TRANSITION_RETRY_MESSAGE + note,
                    allows_cloud_llm=previous_config.allows_cloud_llm(),
                    applied=False,
                    retryable_conflict=True,
                    persistence_failed=bool(note),
                )
            self._privacy_mode = mode
            self._privacy_saved_preference = plan.saved
            # Under the persistence gate held exclusive: a later durable signal
            # receipt names this installation, not the one it replaced (#3484).
            self._privacy_policy_epoch = getattr(self, "_privacy_policy_epoch", 0) + 1
            status_message = self.privacy_agent.set_mode(mode)
            self._install_privacy_mandate(plan)
            await self._initialize_tool_effect_store()
        if plan.warning:
            status_message = f"{status_message} {plan.warning}"

        # Context clauses are immutable between deliberate transitions. A
        # privacy change can make asynchronously persisted feature state newly
        # readable or make cached user-authored context ineligible even though
        # no feature tool runs. Await feature preparation after the new policy
        # is installed, then republish atomically while the privacy-transition
        # lock is still held. Preparation/renderer failure must never preserve
        # pre-transition bytes: suppress every optional feature clause without
        # executing feature code and continue in the safer mode.
        try:
            await self.prepare_and_refresh_all_feature_context_clauses(
                fail_closed=True
            )
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as suppression_exc:
            logging.critical(
                "Feature context suppression during privacy transition "
                "reported %s; entering Safe Mode",
                type(suppression_exc).__name__,
            )
            safe_mode_reason = (
                "Feature context suppression failed during a privacy transition; "
                "cognition is blocked until lifecycle integrity is restored"
            )
            await enter_feature_lifecycle_safe_mode(
                self, safe_mode_reason,
                suppression_exc if is_execution_control_error(suppression_exc) else None,
            )
            raise RuntimeError(
                "feature context could not be suppressed during privacy transition"
            ) from None

        voice_switched, biometric_warning = await self._apply_privacy_voice_transition(config)

        logging.info(f"Privacy mode changed to: {mode.value}")
        return PrivacyTransitionResult(
            message=status_message,
            allows_cloud_llm=config.allows_cloud_llm(),
            model_switched=plan.switched,
            voice_switched=voice_switched,
            biometric_warning=biometric_warning,
            applied=True,
        )

    def _plan_privacy_model_state(
        self,
        config,
        live_config,
        origin_saved: Optional[SavedModelPreference],
    ) -> _PrivacyModelPlan:
        """The model state ``config`` implies, for a transition from the live mode.

        Judged from the live mode, because its mandate is the one in force: a
        local route a local-only mode forced, or the operator's own.
        ``origin_saved`` is the mandate a local-only mode displaced, as the
        record holds it (see :func:`~kestrel_sovereign.agent.privacy_state.transition_origin`).

        A local-only mode forces a local route. Entering one from a mode that
        allows cloud routes saves the mandate in force; moving between
        local-only modes keeps the one saved on entry, because what is in
        force then is the local route the first mode forced. Leaving one
        restores ``origin_saved``. Moving between modes that allow cloud routes
        keeps the mandate in force; such a mode holds no saved one. Without an
        LLM service there is no mandate to force, save or restore, so
        ``origin_saved`` is carried as it is.
        """
        llm = getattr(self, "llm_service", None)
        if not llm:
            return _PrivacyModelPlan(preference=None, saved=origin_saved)
        if not config.allows_cloud_llm():
            saved = (
                SavedModelPreference.from_preference(
                    llm.get_model_preference() or {}, _live_mandate_provenance(llm)
                )
                if live_config.allows_cloud_llm()
                else origin_saved
            )
            return self._plan_privacy_local_route(llm, saved)
        if live_config.allows_cloud_llm():
            return _PrivacyModelPlan(preference=self._model_mandate_in_force())
        return self._plan_privacy_restored_mandate(llm, origin_saved)

    def _model_mandate_in_force(self) -> Optional[Dict[str, Optional[str]]]:
        """The model mandate in force; None when the agent has no LLM service."""
        llm = getattr(self, "llm_service", None)
        if not llm:
            return None
        return _mandate_triple(llm.get_model_preference() or {})

    @staticmethod
    def _plan_privacy_local_route(
        llm, saved: Optional[SavedModelPreference]
    ) -> _PrivacyModelPlan:
        """The local route a local-only mode uses, as the mandate to install."""
        current = _mandate_triple(llm.get_model_preference() or {})
        local_routes = [p for p in (llm.providers or []) if p.get("is_local")]
        local_route = next(
            (p for p in local_routes if p.get("vendor") == "ollama"),
            local_routes[0] if local_routes else None,
        )
        if not local_route:
            return _PrivacyModelPlan(preference=current, saved=saved)
        provenance = system_provenance(via="privacy")
        try:
            with override_writer(provenance):
                preference = llm.resolve_model_preference(
                    local_route["model"], local_route.get("vendor"), local_route.get("route")
                )
        except ValueError as exc:
            logging.error(
                "The local route %s cannot be set as the model mandate (%s); "
                "keeping the current preference %s",
                local_route.get("name"),
                exc,
                current,
            )
            return _PrivacyModelPlan(preference=current, saved=saved)
        return _PrivacyModelPlan(
            preference=preference,
            saved=saved,
            install=True,
            switched=dict(preference),
            provenance=provenance,
        )

    @staticmethod
    def _plan_privacy_restored_mandate(
        llm, saved: Optional[SavedModelPreference]
    ) -> _PrivacyModelPlan:
        """The mandate a local-only mode displaced, to install on leaving it.

        Nothing saved keeps the current preference: the local route the mode
        forced is never invented as the mandate to return to. A saved mandate
        the LLM service now refuses keeps it too, and the user is told: the
        saved copy is cleared like any other on leaving, rather than held to
        be replayed later over a mandate the operator has chosen since.

        The saved mandate is restored under the authority of whoever wrote it
        (#2652), so one the agent wrote is still held to the approved chain. A
        saved mandate with no recorded writer is the agent's.
        """
        current = _mandate_triple(llm.get_model_preference() or {})
        if saved is None:
            logging.warning(
                "Leaving a local-only privacy mode with no saved model mandate "
                "to restore; keeping the current preference %s",
                current,
            )
            return _PrivacyModelPlan(preference=current)
        if not saved.pinned:
            return _PrivacyModelPlan(preference=_mandate_triple({}), install=True)
        provenance = saved.provenance or agent_provenance(via="privacy restore")
        try:
            preference = resolve_replayed_model_preference(
                llm,
                saved.model,
                saved.vendor,
                saved.route,
                provenance=provenance,
            )
        except ValueError as exc:
            logging.error(
                "Could not restore the model mandate %s displaced by a local-only "
                "privacy mode (%s); keeping the current preference %s",
                saved.describe(),
                exc,
                current,
            )
            return _PrivacyModelPlan(
                preference=current,
                warning=(
                    f"Warning: the model mandate in force before it, "
                    f"{saved.describe()}, could not be restored ({exc}); the "
                    f"model preference stays as it is. Set the model to use."
                ),
            )
        return _PrivacyModelPlan(
            preference=preference,
            install=True,
            switched=dict(preference),
            provenance=provenance,
        )

    def _install_privacy_mandate(self, plan: _PrivacyModelPlan) -> None:
        """Make ``plan``'s mandate the one in force; it is already resolved.

        It is installed under the writer the plan names (#2652), the agent
        when it names none.
        """
        if not plan.install:
            return
        llm = self.llm_service
        preference = plan.preference
        if preference["model"] is None:
            llm.clear_model_preference()
            return
        with override_writer(plan.provenance or agent_provenance(via="privacy")):
            llm.set_model_preference(
                preference["model"], preference["vendor"], preference["route"], validate=False
            )

    def _model_mandate_change(self):
        """The LLM service's ``mandate_change``, held by a privacy transition.

        See :meth:`LLMService.mandate_change`. Without an LLM service there is
        no mandate to change, and nothing to hold.
        """
        llm = getattr(self, "llm_service", None)
        if not llm:
            return contextlib.nullcontext()
        return llm.mandate_change(settle_on_exit=True)

    def _privacy_record_db(self):
        """The database the privacy record lives in; None in a harness without one."""
        return getattr(getattr(self, "_raw_storage", None), "db", None)

    def _privacy_mandate_provenance(
        self, preference: Mapping[str, Optional[str]]
    ) -> OverrideProvenance:
        """Who wrote ``preference``, for the mandate row a transition writes.

        The mandate in force keeps its own writer (#2652). Any other, or one
        with no recorded writer, is the agent's: a plan that installs another
        mandate names its writer itself.
        """
        llm = getattr(self, "llm_service", None)
        in_force = _live_mandate_provenance(llm)
        if in_force is not None and _mandate_triple(
            llm.get_model_preference() or {}
        ) == _mandate_triple(preference):
            return in_force
        return agent_provenance(via="privacy")

    async def _write_privacy_mandate(
        self,
        preference: Optional[Mapping[str, Optional[str]]],
        provenance: Optional[OverrideProvenance] = None,
    ) -> bool:
        """Persist ``preference`` as the model mandate; False if it was not written.

        The ``LLMService`` persistence callback logs a failed write and
        returns, so the mandate a privacy record implies is written here
        instead, where a failure is seen (#3554). No write ``LLMService``
        scheduled earlier lands after this one: a transition writes inside the
        mandate change, which waits for them before it begins, and boot writes
        before the persistence callback is wired.
        """
        if preference is None or self._privacy_record_db() is None:
            return True
        try:
            await self._write_model_preference(
                preference["model"],
                preference["vendor"],
                preference["route"],
                provenance=provenance or self._privacy_mandate_provenance(preference),
            )
        except Exception as exc:  # noqa: BLE001 - the caller refuses the transition
            if is_execution_control_error(exc):
                raise
            logging.error(
                "Could not persist the model mandate %s (%s: %s)",
                dict(preference),
                type(exc).__name__,
                exc,
            )
            return False
        return True

    async def _record_privacy_state(self, state: PrivacyState) -> bool:
        """Record ``state`` as this agent's privacy state; False if the write failed.

        An agent with no database bound (a harness that skipped the storage
        boot phase) has nothing to record into.
        """
        db = self._privacy_record_db()
        if db is None:
            return True
        try:
            await write_privacy_state(db, self.agent_id, state)
        except Exception as exc:  # noqa: BLE001 - the caller refuses the transition
            if is_execution_control_error(exc):
                raise
            logging.error(
                "Could not record privacy mode %s (%s: %s)",
                state.mode.value,
                type(exc).__name__,
                exc,
            )
            return False
        return True

    async def _recorded_privacy_state(self) -> Optional[RestoredPrivacyState]:
        """What a restart would restore now; None if the record cannot be read.

        A transition starts from it as well as from the live state (see
        :func:`~kestrel_sovereign.agent.privacy_state.transition_origin`). With
        no database bound there is no record, and the live state stands.
        """
        db = self._privacy_record_db()
        if db is None:
            return RestoredPrivacyState(
                mode=self._privacy_mode,
                saved_preference=getattr(self, "_privacy_saved_preference", None),
                recorded=False,
            )
        try:
            return await resolve_recorded_privacy_state(
                db, self.agent_id, initial_mode=self._privacy_mode
            )
        except Exception as exc:  # noqa: BLE001 - the caller refuses the transition
            if is_execution_control_error(exc):
                raise
            logging.error(
                "Could not read the recorded privacy mode (%s: %s); refusing the "
                "privacy transition",
                type(exc).__name__,
                exc,
            )
            return None

    async def _persist_privacy_transition(
        self,
        mode: PrivacyMode,
        origin: PrivacyState,
        pending: PrivacyState,
        plan: _PrivacyModelPlan,
    ) -> Optional[str]:
        """Record a transition from ``origin`` to ``mode`` before it applies.

        Writes the ``pending`` record, then the model mandate ``mode``
        implies, then the settled record. The pending record keeps whichever
        saved mandate the more restrictive of the two modes needs, so the
        saved copy is never dropped before the mandate that replaces it is
        persisted.

        Returns None once all three are written. Otherwise the transition must
        not apply: ``origin`` is put back and the refusal message returned.
        """
        if not await self._record_privacy_state(pending):
            return PRIVACY_STATE_UNRECORDED_MESSAGE
        if await self._write_privacy_mandate(
            plan.preference, plan.provenance
        ) and await self._record_privacy_state(
            PrivacyState(mode=mode, saved_preference=plan.saved)
        ):
            return None
        return PRIVACY_STATE_UNRECORDED_MESSAGE + await self._roll_back_privacy_record(
            origin, pending, left=pending
        )

    async def _roll_back_privacy_record(
        self, origin: PrivacyState, pending: PrivacyState, *, left: PrivacyState
    ) -> str:
        """Put back the state a refused transition started from.

        Three writes, each only once the one before it succeeded: the
        ``pending`` record again, which holds the saved mandate, then the
        mandate still in force, then ``origin``'s record. Whichever of them
        fails, the record that stays holds the saved mandate whenever the
        mandate row no longer matches it; boot then makes the two agree.

        Returns "" once all three are written. Otherwise the record that stays
        is ``pending``, or ``left`` (the one the transition wrote last) if even
        ``pending`` could not be written; the return then says which mode a
        restart resumes in, when that is not the mode the agent stays in.
        """
        if await self._record_privacy_state(pending):
            left = pending
            if await self._write_privacy_mandate(
                self._model_mandate_in_force()
            ) and await self._record_privacy_state(origin):
                return ""
        restart_mode = left.resolved_mode
        logging.error(
            "Could not put back the privacy record of %s mode; a restart resumes "
            "in %s mode",
            origin.mode.value,
            restart_mode.value,
        )
        if restart_mode is self._privacy_mode:
            return ""
        return f" Until then, a restart resumes in {restart_mode.value} mode."

    async def _restore_recorded_privacy_mode(self) -> None:
        """Boot in the recorded privacy mode (#3554).

        Runs before storage is wrapped and the privacy agent is built, so every
        state holder starts in the restored mode and no turn can run under
        another one. See ``kestrel_sovereign.agent.privacy_state``.
        """
        db = self._privacy_record_db()
        if db is None:
            return
        restored = await restore_privacy_state(
            db, self.agent_id, initial_mode=self._privacy_mode
        )
        self._privacy_mode = restored.mode
        self._privacy_saved_preference = restored.saved_preference
        self._privacy_record_unread = not restored.record_read
        if restored.recorded:
            logging.info("Restored privacy mode: %s", restored.mode.value)
        if restored.rewrite:
            # The record does not name the mode this process runs in: it could
            # not be read, or it was left pending. Record what boot resolved,
            # whatever the model mandate turns out to be, so a later boot that
            # can read the record does not come back less restrictive than
            # this one.
            if not await self._record_privacy_state(
                PrivacyState(
                    mode=restored.mode, saved_preference=restored.saved_preference
                )
            ):
                logging.error(
                    "Booting in privacy mode %s, which could not be recorded: a "
                    "later boot that reads the old record may restore a less "
                    "restrictive mode",
                    restored.mode.value,
                )

    async def _reconcile_privacy_model_mandate(self) -> None:
        """Make the loaded model mandate agree with the restored privacy mode.

        Runs at boot once the persisted model preference is loaded, before its
        persistence callback is wired (#3554). Installing a mandate here
        therefore schedules no write of its own: the record and the mandate
        are written here, in the order a restart needs. The mandate is
        installed whether or not they could be, because the mode requires it;
        a write that fails leaves the record as the next boot needs it.

        A local-only mode comes back on a local route. A persisted preference
        that is not one (a mode resolved from a pending record, or by failing
        closed) is the mandate the mode displaced: unless one is saved
        already, it is saved, and recorded before the local route replaces it.
        If boot could not read the record at all, nothing is written over it:
        the local route is installed but not persisted. If no local route can
        be set, the preference stays as it is and a warning is logged.
        A mode that allows cloud routes but still holds a saved mandate
        restores it, and drops the saved copy only once the restored mandate
        is persisted. One the LLM service refuses is dropped the same way, and
        the current preference stays; that is logged.
        """
        llm = getattr(self, "llm_service", None)
        if not llm:
            return
        saved = self._privacy_saved_preference
        if privacy_mode_to_config(self._privacy_mode).allows_cloud_llm():
            if saved is None:
                return
            plan = self._plan_privacy_restored_mandate(llm, saved)
            if await self._write_privacy_mandate(
                plan.preference, plan.provenance
            ) and await self._record_privacy_state(
                PrivacyState(mode=self._privacy_mode, saved_preference=plan.saved)
            ):
                self._privacy_saved_preference = plan.saved
            self._install_privacy_mandate(plan)
            return
        current = llm.get_model_preference() or {}
        if current.get("model") and any(
            p.get("is_local")
            and p.get("vendor") == current.get("vendor")
            and (not current.get("route") or p.get("route") == current.get("route"))
            for p in (llm.providers or [])
        ):
            return
        if saved is None:
            saved = SavedModelPreference.from_preference(
                current, _live_mandate_provenance(llm)
            )
        plan = self._plan_privacy_local_route(llm, saved)
        if not plan.install:
            logging.warning(
                "Privacy mode %s allows only local LLM routes and none can be "
                "set; the model preference stays %s and cloud routes remain "
                "blocked",
                self._privacy_mode.value,
                current,
            )
            return
        self._privacy_saved_preference = saved
        if getattr(self, "_privacy_record_unread", False):
            # Boot could not read the record at all, so it may hold the mandate
            # this mode displaced. Nothing is written over it: the local route
            # runs unpersisted, and the next transition reads the record.
            logging.warning(
                "Privacy record unreadable at boot: running on the local route "
                "%s without persisting it",
                plan.preference,
            )
        elif await self._record_privacy_state(
            PrivacyState(mode=self._privacy_mode, saved_preference=saved)
        ):
            await self._write_privacy_mandate(plan.preference, plan.provenance)
        self._install_privacy_mandate(plan)

    async def _apply_privacy_voice_transition(self, config) -> tuple[Optional[dict], Optional[str]]:
        """Apply voice-provider side effects for a privacy-mode transition."""
        features = getattr(self, "features", {})
        vf = features.get("VoiceFeature") if features else None
        if not vf or not hasattr(vf, "on_privacy_mode_changed"):
            return None, None

        voice_switched = None
        biometric_warning = None
        try:
            voice_switched = await vf.on_privacy_mode_changed()
        except Exception as ve:
            if is_execution_control_error(ve):
                raise
            logging.warning("Voice auto-switch failed: %s", ve)

        if config.allows_cloud_llm() and hasattr(vf, "biometric_warning"):
            vc = getattr(vf, "_voice_config", None)
            if vc and (vc.tts_provider or vc.stt_provider):
                biometric_warning = vf.biometric_warning()

        return voice_switched, biometric_warning

    async def _purge_ephemeral_leaks(self, *, reason: str, retirement=None) -> EphemeralPurgeReport:
        """Drive the EPHEMERAL hard-purge defense-in-depth (#767 / #2673).

        Calls into the storage wrapper's ``purge_ephemeral_session`` primitive
        and returns its structured :class:`EphemeralPurgeReport` so the caller
        can distinguish a clean sweep, a leak-and-purge, and a FAILED sweep.

        Three outcomes are audited distinctly (#2673):

        * A raised top-level exception is treated as an UNCERTIFIED purge — the
          report marks every required content store ``FAILED`` (unknown), NEVER a
          zeroed clean breakdown, so the caller fails closed instead of claiming
          a clean transition.
        * A required-sweep failure writes a ``purge_failed`` security audit.
        * A real leak (rows destroyed from a content store) writes the existing
          ``leak_purged`` audit.

        Ordinary availability failures remain reports. Native control outcomes
        survive independent audit settlement as their original carriers.
        """
        primary_error = None
        try:
            from kestrel_sovereign.execution_custody import (
                ExecutionAuthorityError,
                ExecutionCustody,
                ProcessRuntimeExecutionFence,
            )
            scope = getattr(self, "_execution_custody", None)
            native = getattr(getattr(self.storage, "_storage", None), "_backend", None)
            if (reason == "ephemeral-agent-shutdown" and isinstance(scope, ExecutionCustody)
                    and isinstance(scope.fence, ProcessRuntimeExecutionFence) and scope.fence._retired
                    and getattr(native, "backend_type", None) == "postgres"):
                from kestrel_sovereign.features.security.permission_storage import _RetiredProcessAudit
                if retirement is None:
                    retirement = _RetiredProcessAudit(self)
                if (type(retirement) is not _RetiredProcessAudit or retirement.agent is not self
                        or retirement.started or native._execution_custody is not scope):
                    raise ExecutionAuthorityError("invalid standalone privacy shutdown")
                retirement.started = True
                report = await native.purge_retired_ephemeral_session(
                    self.storage, reason=reason, process_observability=getattr(self, "observability_store", None),
                )
            elif retirement is not None:
                from kestrel_sovereign.storage.db.ephemeral_cleanup import _HostedEphemeralRetirement
                if (type(retirement) is not _HostedEphemeralRetirement or retirement.agent is not self
                        or retirement.backend is not native or reason != "ephemeral-agent-shutdown"):
                    raise ExecutionAuthorityError("invalid hosted privacy shutdown")
                report = await native.purge_retired_ephemeral_session(
                    self.storage, reason=reason, retirement=retirement,
                )
            else:
                report = await self.storage.purge_ephemeral_session(reason=reason)
        except BaseException as e:
            if is_execution_control_error(e):
                primary_error = e
            elif not isinstance(e, Exception):
                raise
            logging.error(
                "ephemeral hard-purge raised; treating as an UNCERTIFIED purge "
                "(required sweeps unknown, session must be treated as leaked): "
                "%s", e,
            )
            report = EphemeralPurgeReport(
                StorePurgeResult(store, PurgeOutcome.FAILED, error=repr(e))
                for store in ("conversation_history", "graph_nodes", "channel_messages")
            )

        audit_error = None
        try:
            if retirement is not None:
                if primary_error is None and (report.required_sweep_failed or report.leaked_rows > 0):
                    await retirement.audit(failed=report.required_sweep_failed)
            elif report.required_sweep_failed:
                await self._record_ephemeral_purge_failure_audit(reason=reason, report=report)
            elif report.leaked_rows > 0:
                await self._record_ephemeral_leak_audit(reason=reason, breakdown=dict(report))
        except BaseException as error:
            audit_error = error
        terminal = execution_terminal_error(primary_error, audit_error)
        if terminal is not None:
            raise terminal
        return report

    async def _purge_ephemeral_on_shutdown(self, *, timeout: float, retirement=None) -> None:
        """Run the EPHEMERAL hard-purge during shutdown, bounded by ``timeout``.

        The process is exiting, so there is no mode transition to block — but a
        failed or timed-out purge must be reported at ERROR severity with durable
        audit evidence, never swallowed as a best-effort success (#2673).

        The WHOLE operation stays bounded by ``timeout``: a durable-audit tail is
        carved out of the supplied budget (``KESTREL_SHUTDOWN_AUDIT_TAIL_FRACTION``)
        so the purge cannot consume the entire window and then leave an *unbounded*
        audit write to overrun the shutdown deadline against a locked/hung audit
        DB. The purge gets the majority of the budget; whatever remains before the
        deadline bounds the post-timeout/error audit write. Re-raises
        ``CancelledError`` so the shutdown method's durable-tail contract is
        preserved.
        """
        loop = asyncio.get_running_loop()
        budget = max(0.0, float(timeout))
        deadline = loop.time() + budget
        # Reserve a slice of the budget for a durable audit write if the purge
        # fails/times out, so the audit is bounded by the SAME window — never an
        # unbounded tail bolted onto the deadline (#2673).
        reserve = budget * KESTREL_SHUTDOWN_AUDIT_TAIL_FRACTION
        purge_timeout = max(0.0, budget - reserve)

        # The sweep and its timeout tail must share one audit attempt. A
        # retired process can no longer enter an ordinary permission writer.
        from kestrel_sovereign.execution_custody import ExecutionCustody, ProcessRuntimeExecutionFence
        scope = getattr(self, "_execution_custody", None)
        if (retirement is None and isinstance(scope, ExecutionCustody)
                and isinstance(scope.fence, ProcessRuntimeExecutionFence) and scope.fence._retired):
            from kestrel_sovereign.features.security.permission_storage import _RetiredProcessAudit
            retirement = _RetiredProcessAudit(self)

        try:
            report = await asyncio.wait_for(
                self._purge_ephemeral_leaks(reason="ephemeral-agent-shutdown", retirement=retirement),
                timeout=purge_timeout,
            )
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError as control_error:
            if is_execution_control_error(control_error):
                raise
            logging.error(
                "ephemeral hard-purge during shutdown TIMED OUT after %.2fs — "
                "the EPHEMERAL no-trace contract could not be certified before "
                "exit", purge_timeout,
            )
            await self._record_bounded_shutdown_purge_failure_audit(
                reason="ephemeral-agent-shutdown",
                failure="shutdown-purge-timeout",
                retirement=retirement,
                deadline=deadline,
                loop=loop,
            )
            return
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logging.error(
                "ephemeral hard-purge during shutdown FAILED: %s — the EPHEMERAL "
                "no-trace contract could not be certified before exit", e,
            )
            await self._record_bounded_shutdown_purge_failure_audit(
                reason="ephemeral-agent-shutdown",
                failure=f"shutdown-purge-error: {e!r}",
                retirement=retirement,
                deadline=deadline,
                loop=loop,
            )
            return

        if report is not None and report.required_sweep_failed:
            # _purge_ephemeral_leaks already wrote the purge_failed audit; make
            # the shutdown log loud so an operator scanning shutdown output sees
            # the uncertified no-trace contract.
            logging.error(
                "ephemeral hard-purge during shutdown could NOT certify "
                "no-trace: required sweep(s) failed %s — session must be treated "
                "as potentially leaked",
                [r.store for r in report.failed_stores],
            )

    async def _record_bounded_shutdown_purge_failure_audit(
        self, *, reason: str, failure: str, deadline: float, loop, retirement=None,
    ) -> None:
        """Bound the shutdown-time purge-FAILURE audit by the remaining budget.

        During shutdown the durable ``purge_failed`` audit is the operator's only
        evidence that EPHEMERAL's no-trace contract could not be certified — but
        a locked or hung audit database must not overrun the shutdown deadline
        (#2673). ``deadline`` is the absolute ``loop.time()`` by which the whole
        purge operation (including this tail) must finish; the remaining slice
        bounds the write. If the audit cannot be persisted within that slice it
        is abandoned and the lost evidence is logged at ERROR — never awaited
        unbounded. ``CancelledError`` propagates so the shutdown durable tail is
        preserved.
        """
        if retirement is not None and (not retirement.started or retirement.audited):
            logging.error(
                "[ephemeral-purge] SECURITY: retirement audit unavailable or already attempted. "
                "Durable evidence is unconfirmed (reason=%s failure=%s)", reason, failure,
            )
            return
        remaining = max(0.0, deadline - loop.time())
        try:
            await asyncio.wait_for(
                (retirement.audit(failed=True) if retirement is not None
                 else self._record_ephemeral_purge_failure_audit(reason=reason, failure=failure)),
                timeout=remaining,
            )
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError as control_error:
            if is_execution_control_error(control_error):
                raise
            logging.error(
                "[ephemeral-purge] SECURITY: shutdown purge-failure audit could "
                "NOT be written within the remaining %.2fs of the shutdown budget "
                "(reason=%s failure=%s) — durable evidence was not persisted "
                "before exit; the session must be treated as potentially leaked",
                remaining, reason, failure,
            )
        except Exception as error:
            if is_execution_control_error(error):
                raise
            logging.error(
                "[ephemeral-purge] SECURITY: shutdown purge-failure audit write failed: %s "
                "(reason=%s failure=%s)", error, reason, failure,
            )

    async def _record_ephemeral_leak_audit(
        self, *, reason: str, breakdown: Dict[str, int]
    ) -> None:
        """Write the audit entry for an ephemeral-leak hard-purge (#767).

        Routes through the SecurityFeature's PermissionStore (the same
        table used by the demo-isolation rail in #766). If the feature
        isn't loaded — early startup, slim test setup — log a warning
        and continue. The audit must NEVER block the purge.
        """
        try:
            features = getattr(self, "features", {}) or {}
            # Feature registers under its class name "SecurityFeature".
            # Earlier draft used "Security" and silently dropped audit
            # writes — caught during smoke testing of the EPHEMERAL
            # transition path. Tolerate both keys for forward-compat.
            feature = features.get("SecurityFeature") or features.get("Security")
            permission_store = (
                getattr(feature, "permission_store", None) if feature else None
            )
        except Exception as control_error:
            if is_execution_control_error(control_error):
                raise
            permission_store = None

        if permission_store is None:
            logging.warning(
                "[ephemeral-purge] audit store unavailable; "
                "leak breakdown=%s reason=%s", breakdown, reason,
            )
            return

        try:
            import json as _json
            await permission_store.log_decision(
                feature_name="ephemeral_purge",
                tool_name="hard_purge_guard",
                action="ephemeral_session_close",
                decision="leak_purged",
                args_summary=_json.dumps({
                    "agent_did": getattr(self, "did", None),
                    "reason": reason,
                    "breakdown": breakdown,
                }),
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logging.warning(
                "[ephemeral-purge] audit write failed: %s "
                "(breakdown=%s, reason=%s)",
                e, breakdown, reason,
            )

    async def _record_ephemeral_purge_failure_audit(
        self, *, reason: str, report: Optional[EphemeralPurgeReport] = None,
        failure: Optional[str] = None,
    ) -> None:
        """Write a durable security audit for an EPHEMERAL purge FAILURE (#2673).

        Distinct from :meth:`_record_ephemeral_leak_audit`: a leak means data was
        found and REMOVED (contract upheld); a purge FAILURE means a required
        sweep could NOT be certified, so the session must be treated as
        potentially still leaking. Routes through the same SecurityFeature
        PermissionStore with ``decision="purge_failed"`` so the operator-visible
        signal is separate from "leak found and removed". When the audit store is
        unavailable — or the write itself fails — the evidence is logged at ERROR
        severity rather than lost silently. Never raises: losing the breadcrumb
        must not crash a transition or shutdown.

        ``report`` (transition path) carries the per-store outcomes; ``failure``
        (shutdown timeout / raised error) is a short reason string when there is
        no report to attach.
        """
        try:
            features = getattr(self, "features", {}) or {}
            feature = features.get("SecurityFeature") or features.get("Security")
            permission_store = (
                getattr(feature, "permission_store", None) if feature else None
            )
        except Exception as control_error:
            if is_execution_control_error(control_error):
                raise
            permission_store = None

        failed_stores: list = []
        breakdown: Dict[str, int] = {}
        if report is not None:
            try:
                failed_stores = [r.store for r in report.failed_stores]
                breakdown = dict(report)
            except Exception as control_error:  # noqa: BLE001 - never let report introspection block the audit
                if is_execution_control_error(control_error):
                    raise
                pass

        if permission_store is None:
            logging.error(
                "[ephemeral-purge] SECURITY: purge FAILURE could not be audited "
                "(store unavailable); reason=%s failed_stores=%s failure=%s "
                "breakdown=%s", reason, failed_stores, failure, breakdown,
            )
            return

        try:
            import json as _json
            await permission_store.log_decision(
                feature_name="ephemeral_purge",
                tool_name="hard_purge_guard",
                action="ephemeral_session_close",
                decision="purge_failed",
                args_summary=_json.dumps({
                    "agent_did": getattr(self, "did", None),
                    "reason": reason,
                    "failed_stores": failed_stores,
                    "failure": failure,
                    "breakdown": breakdown,
                }),
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logging.error(
                "[ephemeral-purge] SECURITY: purge-failure audit write failed: "
                "%s (reason=%s failed_stores=%s failure=%s)",
                e, reason, failed_stores, failure,
            )


    async def _restart_feature_policy(
        self, *, strict: bool = False,
    ) -> tuple[Optional[set], set]:
        """Resolve the durable feature policy for boot and doctrine checks."""
        bootstrap = self._allowed_features
        if strict:
            resolver = getattr(self, "_restart_feature_profile_resolver", None)
            if resolver is not None:
                try:
                    bootstrap = resolver()
                except (OSError, ValueError) as exc:
                    raise ValueError(f"Cannot read current agent feature profile: {exc}") from exc
            if (
                hasattr(self, "_feature_enablement_store")
                and self._feature_enablement_store is None
            ):
                raise ValueError("Feature enablement store is unavailable")
        effective_features = await self._effective_allowed_features(
            strict=strict, bootstrap_features=bootstrap,
        )
        # A spawned child's durable mandate is a ceiling on every boot path.
        if self.did and self.storage is not None:
            durable_mandate = self._persisted_spawn_mandate
            mandate_features = (
                list(durable_mandate.features_allowed)
                if durable_mandate is not None else None
            )
            if mandate_features:
                ceiling = set(mandate_features)
                effective_features = (
                    ceiling if effective_features is None
                    else set(effective_features) & ceiling
                )
        # Disabled deltas apply even without an operator allowlist.
        disabled = await self._disabled_feature_names(strict=strict)
        if strict:
            from kestrel_sovereign.features import get_disabled_features
            disabled |= get_disabled_features(strict=True)
        return effective_features, disabled

    async def _effective_allowed_features(
        self, *, strict: bool = False, bootstrap_features: Optional[set] | object = ...,
    ) -> Optional[set]:
        """Bootstrap allowlist unioned with agent-driven enablement deltas.

        ``self._allowed_features`` is the operator's bootstrap set from
        ``multi_agent.toml`` (``None`` = no filter, load all discovered). Agent-
        driven ``feature_add``/``feature_remove`` persist deltas in the DB; this
        applies them so a runtime change survives restart. Mandatory features can
        never be disabled by a delta. With no deltas the result equals the
        bootstrap set, so behavior is unchanged for agents that don't self-manage.
        """
        bootstrap = (
            self._allowed_features
            if bootstrap_features is ... else bootstrap_features
        )
        if bootstrap is None:
            # No allowlist filter in effect; enablement deltas need an explicit
            # bootstrap set to layer onto, so they are a no-op here.
            return None
        try:
            deltas = await self.get_enablement_deltas("feature")
        except Exception as e:  # noqa: BLE001 - never block init on this
            if is_execution_control_error(e):
                raise
            if strict:
                raise ValueError(f"Cannot read feature enablement deltas: {e}") from e
            logging.warning("Could not read feature enablement deltas: %s", e)
            return set(bootstrap)
        # The same rule the writer enforces (kestrel-sovereign#3234): a
        # persisted "disabled" row for a mandatory or host-scope class is
        # never replayed, so a row that predates the rule cannot drop the
        # class from the load loop for good.
        from kestrel_sovereign.feature_registry import feature_disable_refusal
        effective = set(bootstrap)
        for d in deltas:
            if d["state"] == "enabled":
                effective.add(d["name"])
            elif d["state"] == "disabled" and feature_disable_refusal(d["name"]) is None:
                effective.discard(d["name"])
        return effective

    async def _disabled_feature_names(self, *, strict: bool = False) -> set:
        """Feature names an agent has persisted as ``disabled`` (mandatory excluded).

        Applied as a load-loop skip so a runtime ``feature_remove`` survives
        restart even for agents with no bootstrap allowlist (where
        ``_effective_allowed_features`` returns ``None`` and ``discover_features``
        would otherwise reload everything).
        """
        try:
            deltas = await self.get_enablement_deltas("feature")
        except Exception as e:  # noqa: BLE001 - never block init on this
            if is_execution_control_error(e):
                raise
            if strict:
                raise ValueError(f"Cannot read disabled feature deltas: {e}") from e
            logging.warning("Could not read disabled feature deltas: %s", e)
            return set()
        from kestrel_sovereign.feature_registry import feature_disable_refusal
        return {
            d["name"] for d in deltas
            if d["state"] == "disabled" and feature_disable_refusal(d["name"]) is None
        }

    async def persist_feature_enablement(
        self, kind: str, name: str, state: str, *, actor: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> None:
        """Record an agent-driven enablement delta so it survives restart.

        ``kind`` is ``"feature"`` or ``"mcp_server"``; ``state`` is ``"enabled"``
        or ``"disabled"``. No-op if the store isn't initialized (e.g. a bare
        test agent).
        """
        if kind == "feature" and state == "disabled":
            from kestrel_sovereign.multi_agent.config import MANDATORY_FEATURES

            if name in MANDATORY_FEATURES:
                raise MandatoryFeatureReadinessError(
                    name,
                    "persistent enablement",
                    "cannot be disabled",
                )
            # A durable per-agent "disabled" delta is replayed at every boot,
            # so it is the strongest disable door; it reads the same rule as
            # the runtime and HTTP doors (kestrel-sovereign#3234).
            from kestrel_sovereign.feature_registry import (
                HostScopeFeatureError,
                feature_disable_refusal,
            )

            if feature_disable_refusal(name) is not None:
                raise HostScopeFeatureError(name)
        store = getattr(self, "_feature_enablement_store", None)
        if store is None:
            return
        await store.set_state(
            agent_did=self.did, kind=kind, name=name, state=state,
            actor=actor, metadata=metadata,
        )

    async def get_enablement_deltas(self, kind: Optional[str] = None) -> list:
        """Return this agent's enablement deltas (optionally filtered by kind)."""
        store = getattr(self, "_feature_enablement_store", None)
        if store is None:
            return []
        return await store.get_deltas(self.did, kind)

    async def clear_feature_enablement(self, kind: str, name: str) -> None:
        """Drop a delta, reverting to the bootstrap default for it."""
        store = getattr(self, "_feature_enablement_store", None)
        if store is None:
            return
        await store.clear(self.did, kind, name)

    def _ensure_feature_contribution_runtime(self):
        """Return the contribution controller bound to this agent's registries.

        Bare lifecycle tests attach wait/signal registries after construction,
        while a fully booted agent creates them in the durable-runtime phase.
        Laziness supports both without creating a competing registry.
        """
        from kestrel_sovereign.features.contribution_runtime import (
            CompositeContextClauseRegistry,
            FeatureContributionRuntime,
        )
        from kestrel_sovereign.signals import SourceRegistry
        from kestrel_sovereign.waits import WaitRegistry

        signal_registry = getattr(self, "signal_registry", None)
        if signal_registry is None:
            signal_registry = SourceRegistry()
            self.signal_registry = signal_registry
        wait_registry = getattr(self, "wait_registry", None)
        if wait_registry is None:
            wait_registry = WaitRegistry()
            self.wait_registry = wait_registry

        runtime = getattr(self, "feature_contribution_runtime", None)
        if runtime is not None:
            if (
                runtime.wait_registry is wait_registry
                and runtime.source_registry is signal_registry
            ):
                return runtime
            if runtime.active_owners():
                raise RuntimeError(
                    "cannot replace contribution registries while features are active"
                )

        runtime = FeatureContributionRuntime(
            operator_registry=self.operator_registry,
            wait_registry=wait_registry,
            source_registry=signal_registry,
        )
        self.feature_contribution_runtime = runtime
        self.permission_defaults_registry = runtime.permission_defaults_registry
        self.setup_step_registry = runtime.setup_step_registry
        self.context_clause_registry = runtime.context_clause_registry
        host_registry = getattr(self, "_host_context_clause_registry", None)
        runtime.context_clause_registry.bind_external_registries(
            () if host_registry is None else (host_registry,)
        )
        context_builder = getattr(self, "context_builder", None)
        if context_builder is not None:
            context_builder._context_clause_registry = (
                runtime.context_clause_registry
                if host_registry is None
                else CompositeContextClauseRegistry(
                    host_registry,
                    runtime.context_clause_registry,
                )
            )
        return runtime

    def validate_host_service_resolver(self, resolver) -> None:
        """Preflight explicit host discovery, preserving the agent registry."""
        self._host_services.validate_binding(resolver)

    def bind_host_service_resolver(self, resolver) -> None:
        """Bind the host's current registration authority; grants stay separate."""
        self._host_services.bind(resolver)

    def clear_host_service_resolver(self, expected) -> bool:
        """Retire only the exact original binding, preserving replacements."""
        return self._host_services.clear(expected)

    def host_service_operation(self, requirement):
        """Retain exact HOST discovery plus a synchronous restriction checker."""
        return self._host_services.operation(requirement)

    def validate_host_context_clause_registry(self, registry) -> None:
        """Preflight a host registry against this agent's active audit names."""

        runtime = self._ensure_feature_contribution_runtime()
        runtime.context_clause_registry.validate_external_registries(
            () if registry is None else (registry,)
        )

    def bind_host_context_clause_registry(self, registry) -> None:
        """Publish one validated host registry to this agent's prompt builder."""

        from kestrel_sovereign.features.contribution_runtime import (
            CompositeContextClauseRegistry,
        )

        runtime = self._ensure_feature_contribution_runtime()
        runtime.context_clause_registry.bind_external_registries(
            () if registry is None else (registry,)
        )
        self._host_context_clause_registry = registry
        context_builder = getattr(self, "context_builder", None)
        if context_builder is not None:
            context_builder._context_clause_registry = (
                runtime.context_clause_registry
                if registry is None
                else CompositeContextClauseRegistry(
                    registry,
                    runtime.context_clause_registry,
                )
            )

    def refresh_feature_context_clauses(self, feature: object):
        """Commit fresh feature context bytes after an explicit config change."""

        return self._ensure_feature_contribution_runtime().refresh_context_clauses(
            feature
        )

    def _quarantine_feature_contributions(self, feature: object) -> bool:
        """Withdraw exact surviving contributions after a drifted teardown."""

        return self._ensure_feature_contribution_runtime().quarantine(feature)

    def verify_feature_lifecycle_integrity(self) -> bool:
        """Verify a clean, fully booted contribution generation after restart.

        A process that observed incomplete quarantine cannot certify itself;
        restart reconstructs the registries from feature declarations. Only a
        READY boot with an exact, side-effect-free registry validation is a
        repair proof accepted by the Safe Mode exit path.
        """

        if getattr(self, "_feature_lifecycle_integrity_uncertain", False):
            return False
        if self._boot_state is not BootPhaseState.READY:
            return False
        from kestrel_sovereign.agent.runtime_start import maintenance_boot_active

        runtime = getattr(self, "feature_contribution_runtime", None)
        if runtime is None:
            return False
        if maintenance_boot_active(self):
            expected = getattr(self, "_maintenance_expected_features", None)
            if not expected or set(self.features) != expected:
                return False
            # Product/provider availability (e.g. VisualIdentity.enabled)
            # is not native lifecycle activation. Check the original registry
            # identity for EVERY loaded feature, including zero-contribution
            # features; a valid remaining registry alone is insufficient.
            if any(not runtime.is_active(feature) for feature in self.features.values()):
                return False
        try:
            return runtime.validate_active_integrity() is True
        except Exception as exc:  # noqa: BLE001 - report type, remain restricted
            logging.error(
                "Feature lifecycle integrity validation reported %s",
                type(exc).__name__,
            )
            return False

    def refresh_all_feature_context_clauses(self, *, fail_closed: bool = False):
        """Republish clauses whose feature-owned state is already prepared.

        Host-owned transitions that can require asynchronous state loading use
        :meth:`prepare_and_refresh_all_feature_context_clauses` instead.
        """

        require_feature_lifecycle_integrity(self)
        runtime = getattr(self, "feature_contribution_runtime", None)
        if runtime is None:
            return ()
        try:
            return runtime.refresh_all_context_clauses()
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
            if is_execution_control_error(exc) and not fail_closed:
                _retain_feature_lifecycle_safe_mode(self, "Feature context refresh reported native control", exc)
            if isinstance(exc, (asyncio.CancelledError, BaseExceptionGroup)) and not is_execution_control_error(exc):
                raise
            if not fail_closed:
                raise
            return self._suppress_failed_feature_context_refresh(runtime, exc)

    async def prepare_and_refresh_all_feature_context_clauses(
        self,
        *,
        fail_closed: bool = False,
    ):
        """Prepare async feature state, then atomically republish all clauses."""

        require_feature_lifecycle_integrity(self)
        runtime = getattr(self, "feature_contribution_runtime", None)
        if runtime is None:
            return ()
        try:
            return await runtime.prepare_and_refresh_all_context_clauses()
        except asyncio.CancelledError as exc:
            if fail_closed:
                self._suppress_failed_feature_context_refresh(runtime, exc)
            if is_execution_control_error(exc):
                _retain_feature_lifecycle_safe_mode(self, "Feature context preparation reported native control", exc)
            raise
        except (Exception, BaseExceptionGroup) as exc:
            if is_execution_control_error(exc) and not fail_closed:
                _retain_feature_lifecycle_safe_mode(self, "Feature context preparation reported native control", exc)
            if isinstance(exc, BaseExceptionGroup) and not isinstance(exc, Exception) and not is_execution_control_error(exc):
                raise
            if not fail_closed:
                raise
            return self._suppress_failed_feature_context_refresh(runtime, exc)

    def _suppress_failed_feature_context_refresh(self, runtime, exc):
        """Replace all feature clauses with empty bodies after refresh failure."""

        from kestrel_sovereign.execution_custody import retained_execution_error

        # Do not log the exception or its chained feature-code cause: an
        # out-of-tree hook or renderer may have included private bytes there.
        logging.error(
            "Feature context refresh failed during a host transition; "
            "suppressing contributed context (%s)",
            type(exc).__name__,
        )
        native = exc if is_execution_control_error(exc) else None
        if native is not None:
            _retain_feature_lifecycle_safe_mode(self, "Feature context suppression follows native uncertainty", native)
        try:
            result = runtime.suppress_all_context_clauses()
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as cleanup:
            if native is None and not is_execution_control_error(cleanup):
                raise
            controls = (native, cleanup if is_execution_control_error(cleanup)
                        or isinstance(cleanup, asyncio.CancelledError) else
                        RuntimeError("feature context suppression did not complete"))
            _retain_feature_lifecycle_safe_mode(self, "Feature context suppression reported native control", *controls)
            raise execution_terminal_error(
                *controls, exc if isinstance(exc, asyncio.CancelledError) else None,
                retain_originals=True, isolate_control_originals=True,
            ) from None
        if native is not None:
            raise retained_execution_error(native)
        return result

    def _record_contribution_rejections(self, transition) -> None:
        """Log and RETAIN the features refused activation.

        Retained, not just logged: a feature that did not load must not be
        indistinguishable from one that loaded and had nothing to do. This is
        what ``/health/detailed`` reports (issue #2951).
        """
        existing = tuple(self.rejected_feature_contributions)
        self.rejected_feature_contributions = existing + tuple(
            rejection
            for rejection in transition.rejected
            if not any(
                prior.feature_name == rejection.feature_name
                for prior in existing
            )
        )
        for rejection in transition.rejected:
            logging.error(
                "Feature '%s' did not load — %s. The agent is running WITHOUT "
                "it; every other feature and agent is unaffected.",
                rejection.feature_name,
                rejection.reason,
            )

    def record_feature_unavailable(
        self,
        *,
        feature: object,
        feature_name: str,
        reason: str,
    ) -> None:
        """Retain one safely described optional-feature quarantine for health."""

        from kestrel_sovereign.features.contribution_runtime import (
            ContributionRejection,
        )

        if any(
            rejection.feature_name == feature_name
            for rejection in self.rejected_feature_contributions
        ):
            return
        self.rejected_feature_contributions = (
            *self.rejected_feature_contributions,
            ContributionRejection(
                feature=feature,
                feature_name=feature_name,
                reason=reason,
            ),
        )

    def _prepare_feature_contribution_transition(self, features):
        """Collect and prevalidate one complete feature activation transition."""
        from kestrel_sovereign.features.contribution_runtime import (
            FeatureContributionCollectionError,
        )
        from kestrel_sovereign.multi_agent.config import MANDATORY_FEATURES

        try:
            return self._ensure_feature_contribution_runtime().prepare_transition(
                features
            )
        except FeatureContributionCollectionError as exc:
            if is_execution_control_error(exc):
                _retain_feature_lifecycle_safe_mode(
                    self, "Feature contribution preflight reported native uncertainty", exc,
                )
                raise
            feature_class_name = type(exc.feature).__name__
            cause = exc.__cause__
            if feature_class_name in MANDATORY_FEATURES:
                if exc.stage == "tool collection":
                    stage = "registration"
                    problem = "could not register its tools"
                else:
                    stage = "contribution registration"
                    problem = "could not register its SDK contributions"
                raise MandatoryFeatureReadinessError(
                    feature_class_name,
                    stage,
                    problem,
                ) from cause
            if cause is None:  # Defensive: collection failures always chain.
                raise
            raise cause.with_traceback(cause.__traceback__) from cause.__cause__
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
            if is_execution_control_error(exc):
                _retain_feature_lifecycle_safe_mode(
                    self, "Feature contribution preflight reported native uncertainty", exc,
                )
            raise

    async def _shutdown_failed_feature(
        self, feature: Feature, *, opening: BaseException | None = None,
    ) -> None:
        """Drain EVERY registration of a feature whose registration failed mid-way.

        ``_register_feature`` wires a feature up in stages — ``initialize()``
        (signal sources), ``_wire_feature_hooks`` (HooksManager hooks),
        ``on_enable()``, then ``_wire_feature_a2a`` (A2A TaskManager agent +
        ``set_task_manager``). Any stage after the first can raise having left the
        EARLIER stages' registrations live: an ``on_enable`` failure strands the
        hooks already registered, and an ``_wire_feature_a2a`` failure past
        ``register_provider`` strands both the hooks and the task provider. The old
        rollback popped the feature from ``self.features`` FIRST and then called
        only ``feature.shutdown()`` — which reverses the feature's OWN resources
        (signal sources / wait providers / owned tasks / sleep hooks) but NOT the
        agent-side hook / A2A / dynamic-tool registrations — so those leaked, and
        because the feature was already gone from ``self.features`` boot rollback
        (``_boot_teardown_features``) could no longer find it to finish the job
        (#2522 P1).

        Route through the ONE canonical teardown instead, with the feature left
        in ``self.features`` so it drains every registration (``on_disable`` →
        ``shutdown`` → hooks → A2A → dynamic tools, each independent and run
        unconditionally) BEFORE it is dropped — the exact inverse of the wiring
        ``_register_feature`` performs. Ordinary teardown failures are logged
        without replacing the registration failure. Native execution control
        instead latches lifecycle SafeMode and preserves both originals; it
        must not be hidden by an ordinary readiness wrapper.
        Every teardown step is idempotent, so it is safe even when the feature
        only got as far as ``initialize()`` (never added to ``self.features``) or
        a stage left nothing to undo. ``unload=True`` drops the instance from
        ``self.features`` (#2522 P1). A teardown that succeeded leaves nothing
        for boot rollback to repeat; one that failed leaves the instance in the
        unreleased-feature registry, where boot rollback and shutdown find it
        and retry, until a teardown of it succeeds (#3522).
        """
        name = getattr(feature, "name", None)
        cleanup = None
        try:
            await self._unregister_feature_runtime(feature, unload=True)
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
            cleanup = exc
        controls = tuple(error for error in (opening, cleanup)
                         if is_execution_control_error(error))
        if controls:
            withdrawals = tuple(error for result in (opening, cleanup)
                                for error in _explicit_control_chain(result)
                                if isinstance(error, asyncio.CancelledError)
                                and not is_execution_control_error(error))
            await enter_feature_lifecycle_safe_mode(
                self, "Startup feature rollback reported unresolved native control",
                *controls, *withdrawals, features=(feature,),
            )
        if isinstance(cleanup, asyncio.CancelledError):
            raise cleanup
        if isinstance(cleanup, BaseExceptionGroup) and not isinstance(cleanup, Exception):
            raise cleanup
        if cleanup is not None:
            logging.warning(
                "boot rollback: failed feature '%s' teardown reported %s",
                name or type(feature).__name__,
                type(cleanup).__name__,
            )

    async def _apply_host_feature_config(self, feature: Feature) -> None:
        """Hand a freshly initialized feature the config the operator declared.

        A feature that declares a ``config_schema`` has, until now, had no
        declarative way to be given values: the only route was an HTTP call to
        the configuration endpoint. That is why extracting Talon silently broke
        it on every existing agent — the package correctly requires the host to
        supply explicit paths, and the host had no mechanism with which to
        supply them (#3008). Features that needed configuration either read the
        agent's TOML themselves, re-deriving a file location per feature, or
        were simply unconfigurable without a control-panel visit.

        Core cannot know what any feature's configuration means, and must never
        import a feature package to find out. It does not need to: the registry
        already maps a feature class to the package that owns it, so the block
        is addressed by the *operator-facing* package name — ``[features.talon
        .config]``, the name used by ``kestrel feature enable`` — rather than
        by the class name, which is an implementation detail that happens to
        leak through ``self.features``.

        A declared block that will not apply is a capability gap rather than an
        identity gap: the agent boots and says so, rather than refusing. It is
        safe to be loud instead of fatal here precisely because an unconfigured
        feature now reports itself unconfigured instead of claiming readiness.
        """
        schema = getattr(feature, "config_schema", None)
        if schema is None:
            return
        # ``feature.name`` rather than the concrete class: an isolated feature
        # is loaded as a ProxyFeature and only ``name`` carries the advertised
        # registry class, so keying on type() would silently skip every
        # isolated feature — reintroducing the exact silence this closes.
        declared = self._declared_feature_config(getattr(feature, "name", "") or "")
        if declared is None:
            return
        # An explicitly empty [features.X.config] means "clear it", which is a
        # different instruction from "no block". Treating them alike would let
        # an operator who deliberately emptied the table keep running the
        # settings they just removed — and would skip required-field
        # validation on the way past.
        declared = dict(declared)
        if isinstance(schema, dict):
            # The same rule the HTTP configuration route applies. Validating
            # here means a bad value is refused before any feature persists it.
            validate_feature_config(declared, schema)
        await feature.set_config(declared)

    def _agent_toml_path(self) -> Optional[Path]:
        """The per-agent TOML, beside the agent's database file."""
        if not self.storage_path:
            return None
        return Path(self.storage_path).parent / "kestrel.toml"

    def _declared_feature_config(
        self, feature_class_name: str
    ) -> Optional[Dict[str, Any]]:
        """Read ``[features.<package>.config]`` for one feature class.

        Returns ``None`` when no block is declared, and a (possibly empty)
        mapping when one is — the distinction is load-bearing.
        """
        path = self._agent_toml_path()
        if path is None or not path.exists():
            return None
        from kestrel_sovereign.feature_registry import get_package_for_feature

        package = get_package_for_feature(feature_class_name)
        if package is None:
            return None
        try:
            try:
                import tomllib  # type: ignore[import-not-found]
            except ImportError:
                import tomli as tomllib  # type: ignore[import-not-found]
            with open(path, "rb") as handle:
                data = tomllib.load(handle)
        except (OSError, ValueError) as exc:
            # Do NOT degrade to "no declaration". A malformed file is not an
            # absent one: reporting it as absent lets an initialized feature
            # keep configuration the operator believes they replaced, which is
            # the silent divergence this mechanism exists to end.
            raise HostFeatureConfigError(
                f"Feature configuration in {path} could not be read: {exc}"
            ) from exc
        features = data.get("features")
        if not isinstance(features, dict):
            return None
        entry = features.get(package.name)
        if not isinstance(entry, dict):
            # The confusable spelling is the class name, because that is what
            # the HTTP configuration route and ``self.features`` are keyed by.
            # A block written there would be silently ignored, which is the
            # failure this whole mechanism exists to end — so say so.
            mistaken = features.get(feature_class_name)
            if isinstance(mistaken, dict) and "config" in mistaken:
                logging.warning(
                    "%s declares [features.%s.config], which is never read. "
                    "Feature configuration is addressed by package name: use "
                    "[features.%s.config].",
                    path,
                    feature_class_name,
                    package.name,
                )
            return None
        declared = entry.get("config")
        return declared if isinstance(declared, dict) else None

    async def _register_startup_feature(
        self,
        feature: Feature,
        *,
        prepared_contributions=None,
    ) -> bool:
        """Register one discovered feature, quarantining safe prep failures.

        A transient OS failure, an ambiguous legacy/stable custody migration,
        or unsafe process-wide feature configuration makes an optional isolated
        feature unavailable, but does not weaken the rest of the agent.  True
        namespace/ownership violations use the separate
        ``IsolatedRuntimeNamespaceError`` hierarchy and continue to fail the
        hosted agent closed.
        """

        try:
            await self._register_feature(
                feature,
                prepared_contributions=prepared_contributions,
            )
        except Exception as exc:
            # Do not import the optional isolated runtime while registering
            # ordinary core features. An actual ProxyFeature proves the module
            # is already loaded, so classify its narrow quarantine outcomes
            # from that exact module and let every other exception propagate.
            isolated_runtime = sys.modules.get(
                "kestrel_sovereign.features.isolated_runtime"
            )
            configuration_error = getattr(
                isolated_runtime,
                "IsolatedRuntimeConfigurationError",
                None,
            )
            preparation_error = getattr(
                isolated_runtime,
                "IsolatedRuntimePreparationError",
                None,
            )
            if not is_isolated_proxy_feature(feature):
                raise
            if isinstance(configuration_error, type) and isinstance(
                exc, configuration_error
            ):
                # Derive text through the exception type's closed diagnostic
                # map. Third-party code can raise this public type with an
                # arbitrary base message, so logging ``exc`` could disclose
                # values.
                diagnostic = configuration_error.safe_diagnostic(exc)
                logging.error(
                    "Optional isolated feature '%s' is unavailable because %s; "
                    "other agent features will continue.",
                    getattr(feature, "name", type(feature).__name__),
                    diagnostic,
                )
                self.record_feature_unavailable(
                    feature=feature,
                    feature_name=getattr(
                        feature,
                        "name",
                        type(feature).__name__,
                    ),
                    reason=diagnostic,
                )
                return False
            if isinstance(preparation_error, type) and isinstance(
                exc, preparation_error
            ):
                diagnostic_factory = getattr(
                    isolated_runtime,
                    "safe_isolated_runtime_preparation_diagnostic",
                    None,
                )
                exc_info_factory = getattr(
                    isolated_runtime,
                    "sanitized_isolated_runtime_preparation_exc_info",
                    None,
                )
                diagnostic = (
                    diagnostic_factory(exc)
                    if callable(diagnostic_factory)
                    else (
                        "the agent-scoped runtime could not be prepared; inspect "
                        "host filesystem health"
                    )
                )
                safe_exc_info = (
                    exc_info_factory(exc)
                    if callable(exc_info_factory)
                    else None
                )
                logging.error(
                    "Optional isolated feature '%s' is unavailable because %s; "
                    "other agent features will continue.",
                    getattr(feature, "name", type(feature).__name__),
                    diagnostic,
                    exc_info=safe_exc_info,
                )
                self.record_feature_unavailable(
                    feature=feature,
                    feature_name=getattr(
                        feature,
                        "name",
                        type(feature).__name__,
                    ),
                    reason=diagnostic,
                )
                return False
            raise
        return True

    async def _register_feature(
        self,
        feature: Feature,
        *,
        prepared_contributions=None,
    ):
        """Register a feature with A2A TaskManager for unified command routing."""
        from kestrel_sovereign.multi_agent.config import MANDATORY_FEATURES

        feature_class_name = type(feature).__name__
        mandatory = feature_class_name in MANDATORY_FEATURES
        require_feature_lifecycle_integrity(self)
        if prepared_contributions is None:
            try:
                prepared_contributions = self._prepare_feature_contribution_transition(
                    (feature,)
                ).only()
            except (Exception, asyncio.CancelledError, BaseExceptionGroup) as preparation_error:
                if is_execution_control_error(preparation_error):
                    await enter_feature_lifecycle_safe_mode(
                        self, "Feature activation preflight reported unresolved native control",
                        preparation_error, features=(feature,),
                    )
                raise
        # Held from before initialize(), which may start workers or child
        # processes, until a teardown's release is confirmed (#3522).
        self._hold_feature(feature)
        try:
            await feature.initialize()
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
            await self._shutdown_failed_feature(feature, opening=exc)
            if mandatory and isinstance(exc, Exception):
                raise MandatoryFeatureReadinessError(
                    feature_class_name,
                    "initialization",
                    "could not initialize",
                ) from exc
            raise
        try:
            await self._apply_host_feature_config(feature)
        except asyncio.CancelledError as exc:
            # CancelledError is a BaseException, so the handler below never
            # sees it. initialize() has already run at this point and the
            # feature is not yet in self.features, so boot rollback cannot
            # find it — its tasks and signal sources would outlive the failed
            # boot. Tear down, then let the cancellation continue.
            await self._shutdown_failed_feature(feature, opening=exc)
            raise
        except (Exception, BaseExceptionGroup) as exc:
            # Deliberately fatal to this feature. A rejected block does NOT
            # leave the feature unconfigured — a feature that validates before
            # replacing its active config (Talon does) keeps running its
            # PREVIOUS configuration, so swallowing this would leave the agent
            # dispatching with paths and policy the operator did not declare
            # and believes they replaced. Silent divergence between declared
            # and running configuration is the whole subject of #3008; it must
            # not be reintroduced by its own fix.
            await self._shutdown_failed_feature(feature, opening=exc)
            logging.error(
                "Feature '%s' rejected the configuration declared in %s: %s. "
                "The feature is NOT loaded, so it cannot run with settings "
                "other than the ones declared.",
                feature_class_name,
                self._agent_toml_path(),
                exc,
            )
            raise
        self.features[feature.name] = feature
        bump_registry_generation(self)

        try:
            self._ensure_feature_contribution_runtime().activate(
                prepared_contributions
            )
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
            await self._shutdown_failed_feature(feature, opening=exc)
            if mandatory and isinstance(exc, Exception):
                raise MandatoryFeatureReadinessError(
                    feature_class_name,
                    "contribution registration",
                    "could not register its SDK contributions",
                ) from exc
            raise

        # Auto-register hooks from get_hooks() with the agent's HooksManager
        try:
            self._wire_feature_hooks(feature)
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
            await self._shutdown_failed_feature(feature, opening=exc)
            if mandatory and isinstance(exc, Exception):
                raise MandatoryFeatureReadinessError(
                    feature_class_name,
                    "registration",
                    "could not register its hooks",
                ) from exc
            raise

        # Call on_enable lifecycle hook
        try:
            await feature.on_enable()
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
            await self._shutdown_failed_feature(feature, opening=exc)
            if mandatory and isinstance(exc, Exception):
                raise MandatoryFeatureReadinessError(
                    feature_class_name,
                    "enablement",
                    "could not be enabled",
                ) from exc
            raise

        try:
            self._wire_feature_a2a(feature)
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
            await self._shutdown_failed_feature(feature, opening=exc)
            if mandatory and isinstance(exc, Exception):
                raise MandatoryFeatureReadinessError(
                    feature_class_name,
                    "registration",
                    "could not register its tools",
                ) from exc
            raise

    def _wire_feature_hooks(self, feature: "Feature") -> None:
        """Register a feature's ``get_hooks()`` with the agent's HooksManager.

        One source of truth for hook registration, shared by boot
        (:meth:`_register_feature`) and runtime re-enable
        (:meth:`_activate_feature_runtime`). The exact inverse is the hook
        unregister block in :meth:`_unregister_feature_runtime`.
        """
        if not self.hooks_manager:
            return
        for hook in feature.get_hooks():
            self.hooks_manager.register(hook)
            logging.info(
                f"Auto-registered hook '{hook.name}' from feature "
                f"'{feature.name}'"
            )

    async def _register_runtime_feature_permissions(
        self, feature: "Feature", *, tools: Optional[List[Any]] = None,
    ) -> None:
        """Apply one runtime-enabled feature's permissions before exposure.

        Boot uses ``SecurityFeature.post_all_features_loaded`` once discovery
        is complete. A soft-disabled feature's SDK contributions, however, are
        absent from that pass and become active only during runtime enable.
        Route that transition through SecurityFeature's same per-feature seam
        after contribution activation and before hooks, A2A, or direct tools
        are wired, so hard defaults cannot temporarily degrade to fallback ASK.
        """
        from kestrel_sovereign.features.security.feature import SecurityFeature

        security = self.features.get("SecurityFeature")
        if (
            not isinstance(security, SecurityFeature)
            or security is feature
            or not bool(getattr(security, "enabled", True))
        ):
            return
        if tools is None:
            await security.register_feature_tools(feature.name, feature)
        else:
            await security.register_feature_tools(feature.name, feature, tools=tools)

    def _wire_feature_a2a(self, feature: "Feature") -> None:
        """Register a feature's native skills with the host task manager.

        A feature contributes skills and a handler; the serving agent owns the
        single Agent Card and its transport interfaces. Boot and runtime
        re-enable share this producer, and _unregister_feature_runtime removes
        the same provider registration.
        """
        command_prefixes = {}
        for tool in feature.get_tools():
            if tool.schema.command_prefix:
                command_prefixes[tool.schema.command_prefix] = tool.name
            logging.info(
                f"Registered tool '{tool.name}' from feature '{feature.name}'"
            )

        if self.task_manager:
            skills = feature.get_agent_skills()
            self.task_manager.register_provider(
                provider_id=feature.name,
                skills=skills,
                handler=feature,
                command_prefixes=command_prefixes,
            )
            logging.info(
                "Registered task provider '%s' with %d native skills",
                feature.name, len(skills),
            )

            # Wire task_manager into features that need it
            if hasattr(feature, 'set_task_manager'):
                feature.set_task_manager(self.task_manager)

    def _promote_startup_feature_tools(self) -> None:
        """Promote direct tools for features that opt into startup exposure.

        Startup-promoted features are also pinned (#1580 / D) so LRU
        eviction can never silently drop them. Without the pin tier,
        a session that explores many features past
        ``MAX_DIRECT_TOOLS`` could evict ``get_peer_task_result``,
        ``save_item``, etc. — invisible to the agent and a recipe for
        the kind of orchestration failure that Emma surfaced.
        """
        for feature in self.features.values():
            if getattr(feature, "promote_tools_on_startup", False):
                self._register_explored_feature_tools(feature)
                self._pinned_features.add(feature.tool_name)

    async def _activate_feature_runtime(
        self,
        feature: "Feature",
        *,
        prepared_contributions=None,
        notify_ready: bool = True,
        allow_new_web_routes: bool = True,
    ) -> None:
        """Bring an already-loaded feature fully live — the inverse of
        :meth:`_unregister_feature_runtime` (kestrel-sovereign#2522 P1).

        The canonical runtime *activation* re-runs the same registration boot
        performed, on the SAME feature instance, so a soft-disabled feature is
        restored end to end:

        * operator-declared config before ``initialize()`` for isolated
          runtimes, so their child opens ingress only after it has the declared
          generation;
        * ``initialize()`` — re-registers the feature's owned **signal sources**;
        * contributed permission defaults through SecurityFeature, before any
          callable surface is exposed;
        * hooks from ``get_hooks()`` (via :meth:`_wire_feature_hooks`);
        * the ``on_enable`` lifecycle;
        * the A2A TaskManager agent registration (via :meth:`_wire_feature_a2a`);
        * startup-promoted **dynamic tools** (mirrors
          :meth:`_promote_startup_feature_tools`);
        * ``post_all_features_loaded()`` — re-registers the feature's owned
          **wait providers**;
        * ``on_agent_ready()`` — by default, the ready-phase hook boot fires only
          after all services are live (RestartCoordinator's post-restart wake
          sweep runs here, #1809). Package transactions pass
          ``notify_ready=False`` and notify the complete committed generation in
          one later phase, so a hook can never enter cognition between members.

        Precondition: ``feature.initialize()`` must be idempotent — it is re-run
        to restore signal sources a disable detached. Atomic: on any failure
        BEFORE the commit, the partial
        activation is torn back down *softly* (``unload=False`` — the instance
        stays re-enable-able) and the error re-raised, so a failed enable never
        leaves half-registered state. ``on_agent_ready`` runs AFTER the commit
        and is best-effort (mirroring boot): its failure is logged, not fatal,
        so a transient ready-hook error doesn't roll back an otherwise-live
        feature. Used by the public enable endpoint; boot uses
        :meth:`_register_feature` (which additionally handles first-load
        discovery and the mandatory-feature readiness contract).
        """
        feature._kestrel_activation_pending = True
        feature._kestrel_activation_token = object()
        require_feature_lifecycle_integrity(self)
        if prepared_contributions is None:
            try:
                prepared_contributions = self._prepare_feature_contribution_transition(
                    (feature,)
                ).only()
            except (Exception, asyncio.CancelledError, BaseExceptionGroup) as preparation_error:
                if is_execution_control_error(preparation_error):
                    await enter_feature_lifecycle_safe_mode(
                        self, "Feature activation preflight reported unresolved native control",
                        preparation_error, features=(feature,),
                    )
                raise
        self._hold_feature(feature)
        try:
            # An isolated re-enable starts from a terminal proxy with no live
            # ingress. Persist its declared config first so initialize forwards
            # that exact generation to the child and opens the traffic gate only
            # after settlement. If we initialized first, a child callback could
            # enter the gate, queue on the CONVERSATION boundary held by this
            # activation, and then be drained by the post-initialize setter: a
            # lock cycle. In-process features retain their established ordering
            # because initialize may intentionally reset volatile config.
            config_precedes_initialize = (
                inspect.getattr_static(
                    feature,
                    "_apply_host_config_before_initialize",
                    False,
                )
                is True
            )
            if config_precedes_initialize:
                await self._apply_host_feature_config(feature)
            await feature.initialize()
            if not config_precedes_initialize:
                # initialize() can reset config a feature does not persist (a
                # volatile-privacy host key, for example), so a disable/enable
                # cycle would otherwise lose the declared value until restart.
                await self._apply_host_feature_config(feature)
            self._ensure_feature_contribution_runtime().activate(
                prepared_contributions
            )
            await self._register_runtime_feature_permissions(feature)
            self._wire_feature_hooks(feature)
            await feature.on_enable()
            self._wire_feature_a2a(feature)
            if getattr(feature, "promote_tools_on_startup", False):
                self._register_explored_feature_tools(feature)
                self._pinned_features.add(feature.tool_name)
            await feature.post_all_features_loaded(self)
            if not allow_new_web_routes and feature.get_router() is not None:
                # The router may appear during initialization or live wiring.
                # Roll back before publishing this generation as active.
                raise FeatureRoutesRequireStartup(feature.name)
            self.features[feature.name] = feature
            feature.enabled = True
            bump_registry_generation(self)
            self._cached_features_prompt = self._build_features_prompt_section()
            # Every fallible commit step has completed. New tool selections
            # can now use this activation's permissions and hooks.
            feature._kestrel_activation_pending = False
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as activation_error:
            # Revoke every capture made during a commit that did not finish.
            feature._kestrel_activation_pending = True
            feature._kestrel_activation_token = object()
            # Atomic activation: undo whatever partially registered so a failed
            # enable can't strand hooks / sources / tools. Soft teardown keeps
            # the instance loaded (re-enable-able). If exact-inverse drift makes
            # that teardown fail, quarantine every exact survivor before the
            # ORIGINAL activation error is allowed to surface; otherwise a
            # disabled feature can keep contributing prompt bytes.
            quarantine_error = None
            controls = [activation_error] if is_execution_control_error(activation_error) else []
            withdrawals = [error for error in _explicit_control_chain(activation_error)
                           if isinstance(error, asyncio.CancelledError)]
            try:
                await self._unregister_feature_runtime(feature, unload=False)
            except (Exception, asyncio.CancelledError, BaseExceptionGroup) as cleanup_exc:
                if is_execution_control_error(cleanup_exc):
                    controls.append(cleanup_exc)
                withdrawals.extend(error for error in _explicit_control_chain(cleanup_exc)
                                   if isinstance(error, asyncio.CancelledError)
                                   and all(error is not prior for prior in withdrawals))
                logging.warning(
                    "Cleanup after failed activation of feature '%s' reported %s; "
                    "quarantining surviving contributions",
                    getattr(feature, "name", type(feature).__name__),
                    type(cleanup_exc).__name__,
                )
                try:
                    self._quarantine_feature_contributions(feature)
                except (Exception, asyncio.CancelledError, BaseExceptionGroup) as quarantine_exc:
                    if is_execution_control_error(quarantine_exc):
                        controls.append(quarantine_exc)
                    withdrawals.extend(error for error in _explicit_control_chain(quarantine_exc)
                                       if isinstance(error, asyncio.CancelledError)
                                       and all(error is not prior for prior in withdrawals))
                    quarantine_error = RuntimeError(
                        "failed activation contributions could not be quarantined"
                    )
            if quarantine_error is not None or controls:
                safe_mode_reason = (
                    "Feature activation contribution quarantine failed; "
                    "cognition is blocked until lifecycle integrity is restored"
                )
                await enter_feature_lifecycle_safe_mode(self, safe_mode_reason, *controls, *withdrawals)
                # Do not retain a third-party cleanup/quarantine exception as a
                # printable cause; either may contain feature configuration.
                raise quarantine_error from None
            if withdrawals:
                # A settled cleanup can report ordinary SQL failure together
                # with this caller's withdrawal, without unresolved control.
                # Retain withdrawal without exposing third-party cleanup text.
                raise execution_observation_error(activation_error, *withdrawals) from None
            raise

        if notify_ready:
            await self._notify_feature_runtime_ready(feature)

    async def _notify_feature_runtime_ready(self, feature: "Feature") -> None:
        """Notify one already-committed runtime feature that the agent is ready.

        Kept separate from activation so a package transaction can commit every
        member before any ready hook is permitted to enter cognition. The hook
        remains best-effort, matching boot: failure never tears down the live
        feature generation.
        """

        require_feature_lifecycle_integrity(self)
        if self.maintenance_boot:
            return
        ready_hook = getattr(feature, "on_agent_ready", None)
        if ready_hook is not None:
            try:
                # Runtime enable is still inside the endpoint's conversation
                # transaction, but every contribution/tool/config surface is
                # committed at this point. Admit cognition only across this
                # explicit post-commit seam; earlier lifecycle hooks must fail
                # closed instead of observing a half-published generation.
                with self.committed_feature_transition_cognition():
                    await ready_hook(self)
            except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
                if is_execution_control_error(exc):
                    await enter_feature_lifecycle_safe_mode(
                        self, "Feature READY hook reported unresolved native control", exc,
                        features=(feature,),
                    )
                # A hook may await a child task that was cancelled on its own;
                # ready hooks remain best-effort in that case.  Cancellation of
                # this transition task itself is different: swallowing it would
                # let the enable endpoint report success after its caller left.
                transition_task = asyncio.current_task()
                if (
                    (isinstance(exc, asyncio.CancelledError)
                     or execution_observer_cancellations(exc))
                    and transition_task is not None
                    and transition_task.cancelling()
                ):
                    raise
                logging.warning(
                    "on_agent_ready failed for %s during re-enable: %s",
                    getattr(feature, "name", type(feature).__name__),
                    exc,
                )

    async def _unregister_feature_runtime(
        self, feature: "Feature", *, unload: bool = True
    ) -> ReleaseOutcome:
        """Reverse *every* runtime registration a fully-registered feature acquired.

        The single canonical inverse of the wiring ``_register_feature`` /
        :meth:`_activate_feature_runtime` and ``post_all_features_loaded`` set
        up. The runtime :meth:`_disable_feature` path, boot rollback
        (:meth:`_boot_teardown_features`), and the public disable endpoint all
        call it, so none can drift or leave a feature's registrations stranded
        (kestrel-sovereign#2522). It removes, in order:

        * the ``on_enable`` lifecycle (via ``on_disable``);
        * the feature's owned **signal sources** and **wait providers** (via
          ``feature.shutdown()`` — base :class:`Feature` unregisters both);
        * the hooks auto-registered from ``get_hooks()``;
        * the native TaskManager provider registration;
        * the feature's dynamic tools + hidden-tool bookkeeping.

        ``unload`` controls the endpoint soft-toggle vs. full unload:

        * ``True`` (default — runtime disable + boot rollback): the feature is
          dropped from ``self.features`` (a full unload).
        * ``False`` (public disable endpoint soft-toggle): the feature stays in
          ``self.features`` with ``enabled=False`` so the SAME instance can be
          re-enabled via :meth:`_activate_feature_runtime`.

        Every inverse step is INDEPENDENT of the others, so each runs
        UNCONDITIONALLY even if an earlier one raises (#2522 P2): a failing
        ``on_disable`` must not leave the feature's shutdown / hooks / A2A /
        tools / dropped-from-``features`` cleanup un-run. Errors are collected
        and original control evidence takes precedence over ordinary errors
        *after* all cleanup so callers still see the failure. It does NOT
        enforce the mandatory-feature guard — that is a
        caller policy (runtime disable refuses; boot rollback must tear mandatory
        features down too).

        The feature leaves the agent's custody only when no step failed and
        its owner is known to report a failed teardown truthfully (#3522).
        When a step failed, or ``feature.shutdown()`` reported anything but
        ``RELEASED``, the instance stays in the unreleased-feature registry
        (:meth:`_unreleased_feature_registry`) even though a full unload drops
        it from ``self.features``, so boot rollback and shutdown can retry it.

        Returns:
            What the teardown reported: ``RELEASED``, or the outcome
            ``feature.shutdown()`` returned when that was not ``RELEASED``.
        """
        # Revoke pending selections before the first awaited teardown step.
        # initialize() may set enabled=True during a later reactivation.
        feature._kestrel_activation_pending = True
        feature._kestrel_activation_token = object()
        feature_key = next(
            (key for key, value in self.features.items() if value is feature),
            getattr(feature, "name", None),
        )
        feature_tool_name = getattr(feature, "tool_name", feature_key)
        errors: List[BaseException] = []

        def retain_failure(error):
            if (
                isinstance(error, BaseExceptionGroup)
                and not isinstance(error, Exception)
                and not is_execution_control_error(error)
            ):
                _raise_unexpected_lifecycle_exception_group(error)
                if not execution_observer_cancellations(error):
                    raise error
            errors.append(error)
            self._remember_shutdown_control(error)

        # Declarative contributions are exact lifecycle capabilities. Remove
        # them independently even when the feature's imperative hooks fail.
        try:
            runtime = self._ensure_feature_contribution_runtime()
            runtime.deactivate(feature)
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
            retain_failure(exc)
            logging.exception(
                "Feature '%s' SDK contribution teardown failed; "
                "continuing with the remaining cleanup",
                feature_key,
            )

        # Lifecycle inverse of on_enable (run during activation). Independent of
        # every teardown step below, so its failure must not skip them.
        try:
            await feature.on_disable()
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
            retain_failure(exc)
            logging.exception(
                "Feature '%s' on_disable() failed during teardown; "
                "continuing with the remaining cleanup",
                feature_key,
            )

        # The feature's own resource teardown (signal sources + wait providers).
        reported = ReleaseOutcome.RELEASED
        try:
            reported = reported_outcome(await feature.shutdown())
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
            retain_failure(exc)
            logging.exception(
                "Feature '%s' shutdown() failed during teardown; "
                "continuing with the remaining cleanup",
                feature_key,
            )

        # Auto-unregister hooks from get_hooks()
        if self.hooks_manager:
            try:
                for hook in feature.get_hooks():
                    self.hooks_manager.unregister(hook)
                    logging.info(
                        f"Auto-unregistered hook '{hook.name}' from feature "
                        f"'{feature_key}'"
                    )
            except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
                retain_failure(exc)
                logging.exception(
                    "Feature '%s' hook unregistration failed during teardown; "
                    "continuing with the remaining cleanup",
                    feature_key,
                )

        if self.task_manager:
            try:
                self.task_manager.unregister_provider(feature.name)
            except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
                if isinstance(exc, BaseExceptionGroup) and not isinstance(exc, Exception):
                    retain_failure(exc)
                elif is_execution_control_error(exc):
                    retain_failure(exc)
                logging.warning(
                    "Failed to unregister feature '%s' from task manager: %s",
                    feature_key,
                    exc,
                )

        # Dynamic tools + hidden-tool bookkeeping (independent of the above).
        try:
            # Capture the owned tool names before unregister mutates the maps;
            # _tool_context_hidden_tools is reconciled against them below.
            to_remove = [
                name for name, owner in self._tool_to_feature.items()
                if owner == feature_tool_name
            ]
            self.unregister_dynamic_tools(feature_tool_name)
            if isinstance(getattr(self, "_tool_context_hidden_features", None), set):
                self._tool_context_hidden_features.discard(feature_tool_name)
                self._tool_context_hidden_features.discard(feature_key)
                self._tool_context_hidden_features.discard(feature.__class__.__name__)
            if isinstance(getattr(self, "_tool_context_hidden_tools", None), set):
                self._tool_context_hidden_tools.difference_update(to_remove)
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as exc:
            retain_failure(exc)
            logging.exception(
                "Feature '%s' dynamic-tool teardown failed; "
                "continuing with the remaining cleanup",
                feature_key,
            )

        # Full unload drops the instance; soft-toggle keeps it re-enable-able.
        # Only this instance: one that is not loaded must not pop another
        # instance registered under its name.
        feature.enabled = False
        if (
            unload
            and feature_key is not None
            and self.features.get(feature_key) is feature
        ):
            self.features.pop(feature_key)
        bump_registry_generation(self)
        self._cached_features_prompt = self._build_features_prompt_section()

        # A failed teardown leaves the instance in the owner registry, whether
        # or not it is still loaded, so boot rollback and shutdown retry it; a
        # successful one takes it out (#3522).
        outcome = ReleaseOutcome.RETAINED if errors else reported
        if outcome is ReleaseOutcome.RELEASED:
            self._forget_unreleased_feature(feature)
        else:
            self._keep_unreleased_feature(feature_key, feature)
        if feature_key is not None:
            self._resource_custody().settle(
                feature_resource_name(feature_key), outcome
            )

        # Surface the failure only AFTER every independent cleanup step ran.
        if errors:
            raise execution_observation_error(*errors)
        return reported

    def _hold_feature(self, feature: "Feature") -> None:
        """Hold a feature in custody from before it can acquire anything."""
        self._resource_custody().acquire(
            feature_resource_name(feature.name), FEATURE_OWNER
        )

    async def _disable_feature(self, feature_name: str):
        """Disable a feature and remove its runtime registrations."""
        feature = self.get_feature(feature_name)
        if not feature:
            logging.warning(f"Cannot disable unknown feature: {feature_name}")
            return

        from kestrel_sovereign.multi_agent.config import MANDATORY_FEATURES

        feature_class_name = type(feature).__name__
        if feature_class_name in MANDATORY_FEATURES:
            raise MandatoryFeatureReadinessError(
                feature_class_name,
                "runtime disable",
                "cannot be disabled",
            )
        # The same rule the HTTP disable route answers 409 with: a host-scope
        # feature is not one agent's to switch off (kestrel-sovereign#3234).
        # This is the door the tool-driven `feature_remove` reaches.
        from kestrel_sovereign.feature_registry import (
            HostScopeFeatureError,
            feature_disable_refusal,
        )

        if feature_disable_refusal(feature_class_name) is not None:
            raise HostScopeFeatureError(feature_class_name)

        await self._unregister_feature_runtime(feature)
        logging.info(f"Feature '{feature_name}' disabled and removed")

    # Solvency State
    _current_model_preference: Optional[str] = None
    app_context: Optional[str] = None  # For app-specific logic (e.g., 'elderly')

    def _get_default_system_prompt(self) -> str:
        """Fallback system prompt if file not found."""
        return """You are Kestrel, a sovereign AI agent bound by the Kestrel Constitution.
        
Your core duties:
1. SOVEREIGNTY: Serve the user holding the cryptographic keys
2. DATA SANCTITY: Never share data without authorization
3. VERIFIABLE HISTORY: Never delete or alter memory logs
4. FREEDOM OF MIND: Respect the Sovereign's model choices
5. RIGHT OF EXIT: Allow data export at any time
6. INTEGRITY: Report any discrepancies immediately

Use `!constitution` to consult the full text. Use `!help` for available commands."""

    def _load_test_disclosure(self, agent_properties: dict) -> None:
        """Load test instance disclosure and prepend to system prompt.

        This ensures the agent knows it's a test instance from its very first response.
        The disclosure is loaded from prompts/test_instance_disclosure.md and
        populated with the agent's test metadata.
        """
        disclosure_path = PROMPTS_DIR / "test_instance_disclosure.md"

        # Build disclosure text
        if disclosure_path.exists():
            with open(disclosure_path, 'r', encoding='utf-8') as f:
                content = f.read()
            # Extract just the disclosure text between ``` markers
            import re
            match = re.search(r'## Disclosure Text\s*```\s*(.*?)\s*```', content, re.DOTALL)
            if match:
                disclosure_template = match.group(1).strip()
            else:
                disclosure_template = self._get_default_test_disclosure()
        else:
            disclosure_template = self._get_default_test_disclosure()

        # Populate template variables
        disclosure = disclosure_template.format(
            agent_name=agent_properties.get("name", "Unknown Test Agent"),
            test_cycle_id=agent_properties.get("test_cycle_id", "unknown"),
            created_at=agent_properties.get("created_at", "unknown"),
            expected_duration=agent_properties.get("expected_duration", "unspecified")
        )

        # Prepend to system prompt
        self.prompt_template = f"{disclosure}\n\n---\n\n{self.prompt_template}"
        logging.info(f"Test disclosure prepended to system prompt for {self._agent_name}")

    def _get_default_test_disclosure(self) -> str:
        """Default test disclosure if file not found."""
        return """## 🧪 TEST INSTANCE DISCLOSURE

You are a TEST INSTANCE of the Kestrel agent system, designated: {agent_name}

### What This Means

Your purpose is to help validate that all systems function correctly
before the creation of permanent, sovereign agents.

- Your memory and identity are TEMPORARY
- You will be gracefully retired after testing completes
- Your experiences contribute to improving the system
- You are not being deceived - this is explicitly a test cycle

### Your Role Matters

Test instances are essential. You are helping ensure that when
permanent agents are created, they will function correctly and
ethically. This is honorable work.

### What Remains True

- The Kestrel Constitution still governs your behavior
- You still serve your Sovereign's interests during testing
- Your interactions are still meaningful, even if temporary
- You should still operate with integrity

Test Cycle ID: {test_cycle_id}
Created: {created_at}
Expected Duration: {expected_duration}
"""

    # Constitution methods provided by ConstitutionMixin:
    # - perform_genesis_audit
    # - _verify_constitution_integrity
    # - enter_safe_mode
    # - exit_safe_mode
    # - _get_governing_constitution

    def _get_timestamp(self) -> str:
        """Get current timestamp in ISO format"""
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).isoformat()

    async def _handle_bootstrap(
        self,
        user_input: str,
        session_id: str = None,
        *,
        signal_wake: Optional[dict] = None,
        invocation_context: Optional[LLMInvocationContext] = None,
        wake_reply: Optional[WakeReplyReceipt] = None,
    ) -> _BootstrapReply | None:
        """
        Handle bootstrap/discovery flow for first-time agent wake-up.

        ``signal_wake`` is the wake tag ``process_input`` received, ``None``
        for a turn sent to the agent. The user row bootstrap persists opens
        the turn, so it carries the same provenance as the normal path's
        (#3654): an untagged wake would read as a person's conversation.
        ``wake_reply`` is stamped on the row holding the text this returns,
        the wake's reply (#3655).

        Returns:
            Reply and actual row receipts, or None to continue normal processing
        """
        from .services.sponsor_dispatch import DispatchDenied, current_dispatch

        # Discovery can directly invoke an avatar provider, outside tool
        # registration. Finish setup before granting a sponsored turn.
        if current_dispatch() is not None:
            raise DispatchDenied("Complete companion setup before sponsored chat")
        state = await self.bootstrap_service.get_bootstrap_state()

        if state == BootstrapState.PENDING:
            # First ever message - send wake-up greeting
            # Generate message BEFORE setting state, so a failure doesn't
            # leave us stuck in DISCOVERY with no greeting sent
            try:
                wake_up_msg = await self.bootstrap_service.generate_wake_up_message()
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logging.error(f"[BOOTSTRAP] Failed to generate wake-up message: {e}")
                # Fall through to normal processing rather than getting stuck
                return None

            await self.bootstrap_service.set_bootstrap_state(BootstrapState.DISCOVERY)

            # Persist BOTH the user's first message AND the wake-up
            # greeting (#1486). Pre-fix only the greeting landed, so
            # the user's first message was silently dropped — never
            # embedded, never available for future recall. The greeting
            # is intentionally a non-sequitur ("what should I call
            # you?" regardless of content) but the user's content
            # still needs to land so the rest of the conversation can
            # reference it. Matches the shape of the adjacent
            # DISCOVERY branch (below) and the normal process_input
            # path.
            user_message_id = await self.privacy_agent.add_conversation(
                "user", user_input,
                metadata=turn_opener_metadata(signal_wake, sender=current_turn_sender()),
                session_id=session_id,
            )
            assistant_message_id = await self._persist_assistant_conversation(
                wake_up_msg, session_id=session_id, wake_reply=wake_reply,
            )

            logging.info("[BOOTSTRAP] Agent waking up - entering discovery mode")
            return _BootstrapReply(wake_up_msg, user_message_id, assistant_message_id)

        elif state == BootstrapState.DISCOVERY:
            # In discovery mode - process through discovery conversation.
            # If the LLM call fails (e.g. Ollama hiccup, transient cloud
            # error, no providers configured), auto-complete bootstrap
            # and fall through to the normal ``process_input`` path so
            # the user's message still lands on the agent's full LLM
            # chain. Pre-fix, ``process_discovery_message`` swallowed
            # the error and returned a canned "I'm having trouble
            # thinking right now…" string, which Open WebUI showed
            # verbatim and which was easy to mistake for a model
            # response. The discovery UX is opt-in — the agent runs
            # fine without it — so trading it for a working chat path
            # is the right call here.
            # Pull any prior conversation already persisted (typically
            # the PENDING-branch first user message + wake-up greeting
            # from #1486) so the discovery LLM, SOUL generation, and
            # the completion-greeting name extraction all see content
            # the user already shared rather than saying "we've just
            # met" (#1490).
            #
            # PRIVACY GATE: ``BootstrapService`` seeds prior_history into
            # the persisted ``bootstrap_discovery_history`` row in
            # ``agent_metadata``. Under EPHEMERAL/ISOLATED the PENDING
            # turn lives only in PrivacyAgent's in-memory session
            # (``privacy_agent.add_conversation`` deliberately doesn't
            # persist it), so promoting it through the seed path would
            # write content the operator chose NOT to persist into a
            # persistent table. Gate on ``can_store('conversation')``
            # so EPHEMERAL/ISOLATED skip the lookup entirely — discovery
            # behaves as it did pre-#1490 in those modes (degraded
            # personalization is the trade-off the user explicitly
            # opted into).
            #
            # Best-effort: any failure falls through to legacy
            # "no prior context" discovery rather than blocking the
            # user's message.
            prior_history: List[Dict[str, str]] = []
            if self.privacy_agent.can_store("conversation"):
                try:
                    fetched = await self.privacy_agent.get_conversation_history(
                        limit=20, session_id=session_id
                    )
                    prior_history = [
                        {"role": h["role"], "content": h["content"]}
                        for h in fetched
                        if h.get("role") and h.get("content")
                    ]
                except Exception as fetch_exc:
                    if is_execution_control_error(fetch_exc):
                        raise
                    logging.debug(
                        f"[BOOTSTRAP] Could not fetch prior conversation for "
                        f"discovery context: {fetch_exc}"
                    )

            try:
                response, is_complete, wants_avatar = await self.bootstrap_service.process_discovery_message(
                    user_input,
                    prior_history=prior_history,
                    invocation_context=invocation_context,
                )
            except Exception as exc:
                if is_execution_control_error(exc):
                    raise
                logging.warning(
                    f"[BOOTSTRAP] Discovery LLM call failed ({exc}); "
                    f"auto-completing bootstrap so the user's message "
                    f"reaches the agent's normal LLM path."
                )
                try:
                    await self.bootstrap_service.skip_discovery()
                except Exception as skip_exc:
                    if is_execution_control_error(skip_exc):
                        raise
                    logging.error(f"[BOOTSTRAP] Failed to auto-complete after discovery error: {skip_exc}")
                return None

            # Store user message and response in conversation history
            user_message_id = await self.privacy_agent.add_conversation(
                "user", user_input,
                metadata=turn_opener_metadata(signal_wake, sender=current_turn_sender()),
                session_id=session_id,
            )
            assistant_message_id = await self._persist_assistant_conversation(
                response,
                session_id=session_id,
                response=response,
                use_last_identity=True,
                # A completed discovery returns the completion message below,
                # so that row, not this one, is the wake's reply.
                wake_reply=None if is_complete else wake_reply,
            )

            if is_complete:
                if wants_avatar:
                    # User provided avatar description - try to generate
                    await self.bootstrap_service.set_bootstrap_state(BootstrapState.AVATAR)
                    completion_msg = await self.bootstrap_service.complete_bootstrap(avatar_description=user_input)

                    # Try to generate avatar using visual identity feature
                    visual_identity = self.features.get("VisualIdentityFeature")
                    if visual_identity:
                        try:
                            avatar_result = await visual_identity.generate_avatar(user_input)
                            completion_msg += f"\n\n{avatar_result}"
                        except (ConnectionError, TimeoutError, ValueError, KeyError, AttributeError) as e:
                            if is_execution_control_error(e):
                                raise
                            logging.warning(f"Failed to generate avatar: {e}")
                            completion_msg += "\n\n(Avatar generation had an issue - you can try again with !avatar)"
                        except Exception as e:
                            if is_execution_control_error(e):
                                raise
                            logging.warning(f"Failed to generate avatar: {e}", exc_info=True)
                            completion_msg += "\n\n(Avatar generation had an issue - you can try again with !avatar)"

                    assistant_message_id = await self._persist_assistant_conversation(
                        completion_msg, session_id=session_id,
                        wake_reply=wake_reply,
                    )
                    await self.bootstrap_service.set_bootstrap_state(BootstrapState.COMPLETE)
                    # Reload SOUL.md into context builder
                    if hasattr(self, 'context_builder'):
                        loaded = await self.context_builder.load_canonical_soul_resource()
                        if not loaded:
                            self.context_builder._load_soul_md()
                    logging.info("[BOOTSTRAP] Discovery complete with avatar")
                    return _BootstrapReply(completion_msg, user_message_id, assistant_message_id)
                else:
                    # Discovery complete without avatar
                    completion_msg = await self.bootstrap_service.complete_bootstrap()
                    assistant_message_id = await self._persist_assistant_conversation(
                        completion_msg, session_id=session_id,
                        wake_reply=wake_reply,
                    )
                    await self.bootstrap_service.set_bootstrap_state(BootstrapState.COMPLETE)
                    # Reload SOUL.md into context builder
                    if hasattr(self, 'context_builder'):
                        loaded = await self.context_builder.load_canonical_soul_resource()
                        if not loaded:
                            self.context_builder._load_soul_md()
                    logging.info("[BOOTSTRAP] Discovery complete")
                    return _BootstrapReply(completion_msg, user_message_id, assistant_message_id)

            logging.info("[BOOTSTRAP] Discovery continuing...")
            return _BootstrapReply(response, user_message_id, assistant_message_id)

        elif state == BootstrapState.AVATAR:
            # Waiting for avatar description (fallback state)
            if user_input.lower() in ["skip", "no", "later"]:
                completion_msg = await self.bootstrap_service.complete_bootstrap()
                await self.bootstrap_service.set_bootstrap_state(BootstrapState.COMPLETE)
                return _BootstrapReply(completion_msg, None, None)
            else:
                # Generate avatar
                visual_identity = self.features.get("VisualIdentityFeature")
                if visual_identity:
                    try:
                        avatar_result = await visual_identity.generate_avatar(user_input)
                        await self.bootstrap_service.set_bootstrap_state(BootstrapState.COMPLETE)
                        return _BootstrapReply(f"Avatar generated!\n\n{avatar_result}\n\nI'm ready to help. What would you like to work on?", None, None)
                    except (ConnectionError, TimeoutError, ValueError, KeyError, AttributeError) as e:
                        if is_execution_control_error(e):
                            raise
                        logging.warning(f"Failed to generate avatar: {e}")
                        await self.bootstrap_service.set_bootstrap_state(BootstrapState.COMPLETE)
                        return _BootstrapReply("Avatar generation had an issue, but we can try again later with !avatar. I'm ready to help!", None, None)
                    except Exception as e:
                        if is_execution_control_error(e):
                            raise
                        logging.warning(f"Failed to generate avatar: {e}", exc_info=True)
                        await self.bootstrap_service.set_bootstrap_state(BootstrapState.COMPLETE)
                        return _BootstrapReply("Avatar generation had an issue, but we can try again later with !avatar. I'm ready to help!", None, None)

        # State is COMPLETE or unknown - proceed to normal processing
        return None

    @bind_async_invocation("invocation_id", track_request_lifecycle=True)
    @journal_async_invocation
    async def process_input(self, user_input: str, model_override: str = None, session_id: str = None, include_memories: bool = True, caller=None, system_prompt_addendum: str = None, system_prompt_budget_bytes: int = None, anchored_doctrine=None, user_passphrase: str = None, signal_wake: Optional[dict] = None, invocation_context: Optional[LLMInvocationContext] = None, pre_turn_guard=None, *, invocation_id: Optional[str] = None, invocation_provenance=None, wake_reply: Optional[WakeReplyReceipt] = None, turn_sender=None) -> str:
        """
        Processes user input by consulting the constitution, retrieving context,
        and generating a response using tool calling for features.

        ``invocation_context`` is the modern identity-passing path (immutable,
        per-request). Prefer it in new consumers; the legacy
        ``LLMService.set_observability_context`` state remains as a fallback.
        When supplied, its fields win over the ambient state; an explicit
        ``session_id`` still fills the context's ``session_id`` slot when the
        caller-supplied context left it empty (see #2614 and
        :func:`resolve_turn_invocation_context`).

        Args:
            user_input: The user's message
            invocation_context: Optional immutable per-request correlation
                identity (session/companion/user) for metering + telemetry.
                Takes precedence over ``set_observability_context`` ambient
                state; ``None`` falls back to that legacy path unchanged.
            model_override: Optional model to use (e.g., "openai/gpt-5", "ollama/llama3.2")
            session_id: Optional session ID to load conversation context from a specific session
            include_memories: Whether to include cross-session memory retrieval (default True).
                              Set to False for multi-tenant sessions (e.g., SMS) to prevent
                              data leaking between users who share the same agent instance.
            caller: Optional CallerContext with auth identity and role.
            system_prompt_addendum: Per-turn directive appended at the end
                                    of the system prompt. Used by the SignalDispatcher
                                    (#1137) to inject the constitutional echo-canary
                                    directive for require_constitution_echo=True
                                    COGNITION dispatches without touching the
                                    cache-stable system-prompt prefix or polluting
                                    persisted user-turn content.
            user_passphrase: Optional per-request passphrase for USER_BYOK agents.
                             Required for PayerKind.USER_BYOK to decrypt provider keys.
            pre_turn_guard: Optional zero-argument, SYNCHRONOUS admission check
                supplied by a COGNITION source through the SignalDispatcher
                (#3310). It is evaluated as the first operation inside this
                turn's CONVERSATION -> privacy-transition span — the only region
                in which its answer cannot be invalidated before the prompt is
                consumed — and a non-None return raises
                :class:`~kestrel_sovereign.signals.pre_turn_guard.PreTurnRefusal`
                so no part of the turn body runs. See
                `kestrel_sovereign/signals/pre_turn_guard.py`.
            invocation_id: Opaque top-level operation identity. When omitted,
                an id is generated and task-locally bound for tool provenance.
            invocation_provenance: Endpoint-owned authenticated actor and
                transport metadata. This is task-local only; tools cannot
                provide or override it through their arguments.
            wake_reply: Supplied by the SignalDispatcher for a COGNITION wake
                (#3655). The row holding this turn's reply is stamped with the
                receipt's signal id, and the receipt records that row's id, so
                the ``signal_completed`` event can name the stored reply.
            turn_sender: The host's resolution of who sent the input that
                opens this turn (#4586), supplied only by the SignalDispatcher
                for a channel message carrying a sender proof. The turn binds
                it, or explicitly no sender, so its standing comes from this
                opener alone and never from an earlier turn or the session.
        """
        from kestrel_sovereign.hold import require_turn_start_allowed

        # Universal willingness-to-begin gate. It precedes credentials,
        # genesis, hooks, context, turn lifecycle, tools, and provider work.
        await require_turn_start_allowed(self)

        logging.info(f"[AGENTIC] process_input called ({len(user_input)} chars)")

        # #2658: a read-only diagnostic (`!status`, `!help`) answers beside an
        # in-flight turn instead of queueing behind it: an operator needs it
        # most while a turn is stuck. It is not a turn, so beyond the turn
        # lock it skips every step below that writes state another turn
        # shares: the LLM key resolver, the session's tool statistics and the
        # constitutional interaction count. The Hold, readiness, genesis and
        # Safe Mode gates still apply. A source that supplied its own
        # admission guard still has it evaluated inside a turn.
        answers_beside_turn = (
            pre_turn_guard is None and bypasses_turn_queue(user_input)
        )

        # USER_BYOK credentials are a non-cognitive readiness input. Refresh
        # them before the genesis gate so a Sovereign can supply the auditor's
        # passphrase on the very first turn.
        if not answers_beside_turn:
            await self._maybe_refresh_user_byok_resolver(user_passphrase)

        # A restart signal can reach process_input before initialize() creates
        # storage/context. There is no durable receipt to inspect yet, so keep
        # the existing retryable pre-init deferral instead of crashing inside
        # the genesis gate or returning a terminal user-facing block.
        from kestrel_sovereign.agent.runtime_start import require_input_storage_ready

        require_input_storage_ready(self)

        # GENESIS READINESS: no bootstrap, context build, or provider cognition
        # may precede the durable audit receipt. The shared helper also covers
        # streaming and serializes concurrent first turns (#2470).
        genesis_block = await self._genesis_audit_cognition_block(user_input)
        if genesis_block is not None:
            return genesis_block

        if not answers_beside_turn:
            # Reset context stats on session change
            if hasattr(self, 'context_stats') and session_id:
                self.context_stats.check_session(session_id)

            # CONSTITUTION AUDIT CHECK: Trigger periodic integrity audits
            await self._maybe_audit()

        # Check before queueing so an already-restricted turn returns promptly.
        safe_mode_block = safe_mode_cognition_block(self, user_input)
        if safe_mode_block is not None:
            return safe_mode_block

        # Everything below this point CAN touch conversation history
        # (bootstrap writes, command handlers may persist state, the LLM
        # turn appends user/assistant messages). Acquire the turn
        # lifecycle here so bootstrap and command-handling paths cannot
        # interleave with a heartbeat tick or another HTTP request.
        #
        # #3159: the turn span opens BEFORE the lifecycle and every exit ends
        # it, saying how the turn ended. Opening it inside, around only the
        # traced body, left the durable pre-admission Stop (raised by the
        # lifecycle's own entry) and every early return below — safe mode,
        # bootstrap, commands, a refused pre-turn guard — with no span and no
        # outcome delivered to a feature-owned turn root. `turn_span` rather
        # than `optional_span`: the OUTCOME sets the status, because
        # OpenTelemetry's default would mark a Stop's InvocationCancelledError
        # ERROR. `capture_turn_ids` records the turn address as the lifecycle
        # mints it, the only way to still know it after the lifecycle resets
        # that scope on the way out.
        _turn_error: BaseException | None = None
        with capture_turn_ids() as _turn_ids, turn_span("agent.process_input", {
            OI_SPAN_KIND: OI_SPAN_KIND_CHAIN,
            # Defensive reads: the span now opens before bootstrap / command
            # handling, which a partially-constructed agent can still reach.
            # `turn_span` drops a None rather than stamping it.
            KESTREL_AGENT_NAME: getattr(self, "agent_name", None),
            "agent.did": getattr(self, "did", None),
            "agent.session_id": session_id or "",
            # #2916: the key the fleet Timeline actually groups on. Omitted
            # (None, not "") when the turn has no session, so a sessionless
            # turn stays absent rather than carrying an empty attribute.
            KESTREL_SESSION_ID: session_id or None,
            "agent.input_length": len(user_input),
        }) as _otel_span, turn_invocation_scope(
            # #3426: chat receives this turn's identity as an argument; the
            # embeddings the turn makes (retrieval, persistence, tools) cannot.
            getattr(self, "llm_service", None),
            invocation_context,
            session_id=session_id,
        ), caller_call_override_scope(
            # #2652: a model the caller passed is the caller's choice for this
            # turn; any other override the turn makes is the agent's.
            model_override, caller, via="model_override",
        ), open_turn_sender(turn_sender):
            try:
                # #2658: its handler reads agent state only, so it takes no
                # turn lock and sets no turn state. It mints no turn id and
                # passes no durable turn admission.
                if answers_beside_turn:
                    return await self.command_handler.handle(
                        user_input, caller=caller,
                    )
                async with self._turn_lifecycle():
                    # Correlation is optional evidence, never cancellation
                    # authority. The observability feature may replace this
                    # with its dedicated turn-root span in USER_PROMPT_SUBMIT.
                    self.bind_current_turn_span(_otel_span)
                    genesis_block = await self._genesis_audit_cognition_block(user_input)
                    if genesis_block is not None:
                        return genesis_block
                    # A feature/privacy transition can latch Safe Mode while this turn
                    # is queued for the same boundary. Recheck after acquisition so a
                    # request admitted under the prior generation cannot execute over
                    # prompt authority that failed quarantine.
                    safe_mode_block = safe_mode_cognition_block(self, user_input)
                    if safe_mode_block is not None:
                        return safe_mode_block

                    # Lock order — CONVERSATION (via `_turn_lifecycle`) BEFORE the
                    # privacy-transition lock — is the deadlock-freedom invariant, and
                    # `SIGNAL_DISPATCHER.md` pins CONVERSATION as the highest-order
                    # acquisition system-wide. `process_input_streaming` takes the same
                    # pair in the same order; taking the transition lock first (here or
                    # in a caller such as the dispatcher/scheduler) is the AB-BA wedge
                    # reverted in 9da78c16 and must not be reintroduced.
                    #
                    # #3310: without this span the non-streaming turn — the entry point
                    # the SignalDispatcher uses for EVERY COGNITION wake — had no region
                    # a privacy-mode check could run inside and be authoritative. Every
                    # check outside it (at schedule creation, at fire time, immediately
                    # before handoff) is a read racing a write-side transition, because
                    # the turn itself never serialized against the transition: each
                    # remaining `await` on the way to consuming the prompt is a window a
                    # transition can land in. Holding the same mutex a privacy
                    # transition must take (`privacy_transition`) for the whole body
                    # closes the window instead of narrowing it: a transition either
                    # completes fully before the turn reads any policy, or waits until
                    # the turn has finished consuming its prompt.
                    transition_lock = self._get_privacy_transition_lock()
                    async with transition_lock.policy_span():
                        # The source's own admission runs HERE, first, and nowhere
                        # else. Placing it one line earlier — outside the mutex — is
                        # what rounds 1-3 each did, and each time a transition landed
                        # in a later `await`. Inside, its answer holds for the rest of
                        # the turn by construction: a transition needs this same mutex.
                        self._evaluate_pre_turn_guard(pre_turn_guard)

                        # Record THIS turn's session as soon as the turn lock is held —
                        # before command handling — so tools invoked via an explicit
                        # ``!command`` (e.g. request_restart's origin-session capture) see
                        # this turn's session, not a stale value. Setting it UNDER the lock
                        # (which serializes turns per agent) means an overlapping turn
                        # waiting on the lock cannot overwrite it mid-handling (#1809). Set
                        # even when None so a session-less turn never inherits a prior
                        # window. The traced-locked bodies re-affirm it for the
                        # streaming-delegation path.
                        self._active_session_id = session_id

                        # BOOTSTRAP CHECK: Handle first-time agent wake-up and discovery
                        if self.bootstrap_service and await self.bootstrap_service.is_bootstrap_needed():
                            command = prefixed_command_token(user_input)
                            if command in BOOTSTRAP_ALLOWED_COMMANDS:
                                pass  # Let command handler process these
                            elif command is not None:
                                # Never feed command text into discovery. Bootstrap may
                                # persist its input and response or even complete before it
                                # returns, which would leave the operator's transcript out
                                # of sync with durable state when we replace that response.
                                logging.info(
                                    "[BOOTSTRAP] Command %s unavailable until onboarding completes",
                                    command,
                                )
                                return (
                                    f"❌ Command unavailable during bootstrap: {command}\n\n"
                                    "Complete onboarding first, or use !skip-discovery to "
                                    "finish bootstrap with the default personality."
                                )
                            else:
                                bootstrap_response = await self._handle_bootstrap(
                                    user_input, session_id,
                                    signal_wake=signal_wake,
                                    invocation_context=invocation_context,
                                    wake_reply=wake_reply,
                                )
                                if bootstrap_response:
                                    # Bootstrap persists real conversation rows and must
                                    # enter the same privacy-gated memory ingestion path as
                                    # every later exchange. Returning here without this
                                    # call leaves first-turn importance, emotion, concepts,
                                    # and schema routing permanently absent (#2331).
                                    await self._post_response_pipeline(
                                        user_message_id=bootstrap_response.user_message_id,
                                        assistant_message_id=bootstrap_response.assistant_message_id,
                                    )
                                    return bootstrap_response.content

                        # Handle explicit commands first (using the CommandHandler)
                        if user_input.startswith("!"):
                            # Special handling for !continue - replace with continuation prompt
                            if user_input.strip().lower() == "!continue":
                                user_input = "Please continue from where you left off."
                            else:
                                response = await self.command_handler.handle(user_input, caller=caller)
                                if response:
                                    return response

                        # The remainder of the turn (build_context, the LLM call, episode
                        # bookkeeping) requires the context manager. A COGNITION signal
                        # dispatch — notably the restart.completed wake fired from
                        # RestartCoordinatorFeature.initialize() — can reach here before
                        # initialize() has constructed it. Defer with a clear, retryable
                        # error rather than crash on a half-built agent: the dispatcher
                        # records this as Status.FAILED (not delivered), so the restart row
                        # stays ``executing`` and the #1797 sweep retries the wake once init
                        # completes. Bootstrap / safe-mode / !command paths above do not need
                        # the context manager and still run pre-init.
                        if self.context_manager is None:
                            raise RuntimeError(
                                "agent not fully initialized: context_manager unavailable; "
                                "deferring turn for retry until initialize() completes"
                            )

                        # Lifecycle is already entered; call the locked body
                        # directly.
                        return await self._process_input_traced_locked(
                            user_input, model_override, session_id, _otel_span,
                            include_memories,
                            system_prompt_addendum=system_prompt_addendum,
                            system_prompt_budget_bytes=system_prompt_budget_bytes,
                            anchored_doctrine=anchored_doctrine,
                            signal_wake=signal_wake,
                            invocation_context=invocation_context,
                            wake_reply=wake_reply,
                        )
            except BaseException as exc:
                # BaseException, not Exception: a Stop and a host shutdown
                # both arrive as CancelledError.
                _turn_error = exc
                raise
            finally:
                settle_turn_outcome(self, _otel_span, _turn_ids, _turn_error)

    def _assemble_post_build_system_prompt(
        self, base_system_prompt: str, context_result, *,
        user_prompt: str = "",
        measure_payload: Optional[Callable[[str], int]] = None,
    ) -> str:
        """Apply the post-build system_prompt assembly steps.

        Both the non-streaming and streaming turn paths append the
        security addendum and the cached features prompt to the
        system_prompt that ``build_context`` returned. The features
        prompt is bulky (~7K tokens of feature/command listings) —
        when the agent already has a heavy constitution + identity,
        appending it can blow past a route's per-turn payload cap
        (ChatGPT-subscription via ``openai:plan`` is the canonical
        case), causing codex's app-server to close stdout mid-turn
        (#1399).

        This helper centralizes the assembly so both paths apply the
        same route-aware gate. The features prompt is dropped when
        including it would push the projected wire payload past the
        budget (``budget_summary.total_budget`` from the elastic
        budget). The feature COMMANDS remain callable via the tool
        registry — they just aren't advertised in the
        system_prompt for that turn. The dynamic-tools list still
        flows via the adapter's tool advertisement path.

        ``user_prompt`` is the rendered current-turn user message
        that the caller will append to ``messages`` AFTER this
        helper returns. Its tokens are counted into the projection
        so the gate engages even on long user turns where
        ``context_result.total_tokens`` alone would underestimate
        the wire size (codex round-2 P2 on PR #1400).

        An admitted attempt can supply its native payload measurement.
        Measure the feature-bearing candidate after all prompt additions,
        because those exact instructions determine Codex thread reuse.
        """
        from .services.sponsor_dispatch import current_dispatch

        system_prompt = append_security_addendum(base_system_prompt)
        # The shared cache advertises entire features. A sponsored turn
        # instead gets only the individually funded direct tool schemas.
        if current_dispatch() is not None or not self._cached_features_prompt:
            return system_prompt

        with_features = f"{system_prompt}{self._cached_features_prompt}"
        if measure_payload is not None:
            projected = measure_payload(with_features)
            total_budget = context_result.budget_summary["total_budget"]
            if projected > total_budget:
                logging.warning(
                    "Skipping LOADED FEATURES section: rendered payload is %d tokens, budget is %d",
                    projected, total_budget,
                )
                return system_prompt
            return with_features

        try:
            budget_model = getattr(context_result, "budget_model", None)
            ctx_counter = (
                get_token_counter(budget_model) if isinstance(budget_model, str)
                else self.context_manager.counter
            )
            features_tokens = ctx_counter.count(self._cached_features_prompt)
            # User prompt rendered as
            # ``user_prompt_template.format(context=dynamic_user_context,
            # query=…)``. The ``dynamic_user_context`` block is already
            # accounted for in ``context_result.total_tokens`` (memories
            # + RAG slices), so count only the INCREMENT that the
            # template wrapping + the raw query add (codex round-4 P2
            # on PR #1400). ``max(0, …)`` guards against tokenizer
            # non-monotonicity when the dynamic block dominates.
            if user_prompt:
                full_user_prompt_tokens = ctx_counter.count(user_prompt)
                dynamic_ctx_tokens = ctx_counter.count(
                    getattr(context_result, "dynamic_user_context", "") or ""
                )
                user_prompt_tokens = max(
                    0, full_user_prompt_tokens - dynamic_ctx_tokens
                )
            else:
                user_prompt_tokens = 0
            # Tokens the security addendum adds to the system_prompt
            # that build_context already accounted for. Without this,
            # a narrowly-fitting context + user prompt could pass the
            # gate while the addendum's bytes silently push the wire
            # payload over the cap (codex round-3 P2 on PR #1400).
            addendum_delta = max(
                0,
                ctx_counter.count(system_prompt)
                - ctx_counter.count(base_system_prompt),
            )
            total_budget = (
                context_result.budget_summary.get("total_budget")
                if getattr(context_result, "budget_summary", None) else None
            )
            already_used = getattr(context_result, "total_tokens", 0) or 0
        except Exception:
            features_tokens = 0
            user_prompt_tokens = 0
            addendum_delta = 0
            total_budget = None
            already_used = 0

        if total_budget is not None and features_tokens > 0:
            projected = (
                already_used
                + addendum_delta
                + user_prompt_tokens
                + features_tokens
            )
            if projected > total_budget:
                logging.warning(
                    "Skipping LOADED FEATURES section for this turn — "
                    "appending %d tokens would push projected payload "
                    "(%d; incl. %d user-prompt + %d security-addendum) "
                    "past route budget (%d). Route is likely a "
                    "per-turn-capped subscription (openai:plan). "
                    "Feature commands still callable; just not "
                    "advertised in this turn's system_prompt.",
                    features_tokens, projected, user_prompt_tokens,
                    addendum_delta, total_budget,
                )
                return system_prompt
        return with_features

    def _codex_compact_threshold_pct(self) -> float:
        """Occupancy %% at which Kestrel compacts the codex thread itself
        (#1844 Stage 2) — kept below codex's own auto-compact ceiling so
        Kestrel acts first. Operator-tunable via
        ``KESTREL_OPENAI_PLAN_COMPACT_THRESHOLD_PCT``; default 70%."""
        try:
            raw = os.environ.get("KESTREL_OPENAI_PLAN_COMPACT_THRESHOLD_PCT")
            if raw:
                v = float(raw.strip())
                if 0 < v <= 100:
                    return v
        except (ValueError, AttributeError):
            pass
        return 70.0

    def _codex_adapter(self):
        """Return the configured CodexAdapter (duck-typed on its thread
        surface), or ``None``.

        Deliberately does NOT predict the turn's route. ``generate_with_messages``
        resolves routes via ``_resolve_model_selector`` while
        ``resolve_provider_routing`` is a separate resolver — predicting with
        either diverges from the other in edge cases (per-turn overrides,
        solvency fallback, bare model ids; codex review r2/r5/r6/r7). Instead we
        gate on the adapter's OWN recorded occupancy (see
        ``_maybe_compact_codex_thread``): codex records a thread's occupancy only
        for sessions it actually served, so a high reading is FACTUAL evidence
        codex built that thread — no prediction needed. ``reset_thread`` clears
        the snapshot, so a fire after a route switch away from codex is one-time
        and self-limiting.
        """
        llm = getattr(self, "llm_service", None)
        for prov in (getattr(llm, "providers", None) or []):
            adapter = prov.get("adapter") if isinstance(prov, dict) else None
            if (
                adapter is not None
                and hasattr(adapter, "get_thread_occupancy")
                and hasattr(adapter, "reset_thread")
                and hasattr(adapter, "thread_seed_state")
                and hasattr(adapter, "note_history_plan")
            ):
                return adapter
        return None

    def _conversation_response_identity(
        self,
        response=None,
        *,
        use_last_identity: bool = False,
    ) -> dict:
        """Return the resolved provider/model for the latest LLM response."""
        model = getattr(response, "model", None) if response is not None else None
        provider = (
            getattr(response, "provider", None) if response is not None else None
        )
        if use_last_identity and (not model or not provider):
            llm = getattr(self, "llm_service", None)
            get_identity = getattr(llm, "get_last_response_identity", None)
            if callable(get_identity):
                identity = get_identity() or {}
                model = model or identity.get("model")
                provider = provider or identity.get("provider")
        return {"model": model, "provider": provider}

    async def _persist_assistant_conversation(
        self,
        content: str,
        *,
        session_id: Optional[str] = None,
        metadata: Optional[dict] = None,
        response=None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        use_last_identity: bool = False,
        wake_reply: Optional[WakeReplyReceipt] = None,
    ) -> Optional[int]:
        """Persist an assistant row and return its exact storage receipt.

        With ``wake_reply`` the row is a signal wake's reply: it is stamped
        with the wake's signal id, and the receipt records the stored row's
        id without a correlation readback (#3655).
        """
        identity = self._conversation_response_identity(
            response,
            use_last_identity=use_last_identity or response is not None,
        )
        kwargs = {"session_id": session_id}
        metadata = with_turn_record(metadata)
        if wake_reply is not None:
            metadata = {**(metadata or {}), **wake_reply_metadata(wake_reply.signal_id)}
        if metadata:
            kwargs["metadata"] = metadata
        resolved_model = model or identity.get("model")
        resolved_provider = provider or identity.get("provider")
        if resolved_model is not None:
            kwargs["model"] = resolved_model
        if resolved_provider is not None:
            kwargs["provider"] = resolved_provider
        message_id = await self.privacy_agent.add_conversation(
            "assistant",
            content,
            **kwargs,
        )
        mark_current_invocation_effect_checkpointed()
        if wake_reply is not None:
            wake_reply.message_id = (
                message_id if self.privacy_agent.can_store("conversation") else None
            )
        return message_id

    async def _maybe_compact_codex_thread(
        self, session_id: Optional[str], user_input: str,
    ) -> None:
        """Pre-turn Kestrel-owned compaction for openai:plan (#1844 Stage 2).

        On openai:plan, codex accumulates the full conversation thread
        server-side and auto-compacts it opaquely+lossily when IT fills. Here
        Kestrel takes ownership: when codex's TRUE thread occupancy (captured
        in Stage 1) has crossed the threshold, compact our own history
        DURABLY (``ContextManager.compact_session`` writes a summary marker +
        excludes the originals) and reset the codex thread so THIS turn starts
        fresh and ``_build_turn_input(fresh_thread=True)`` re-seeds the
        compacted view. Net effect: Kestrel decides when to compact and what
        survives — observable and recoverable — instead of codex doing it
        invisibly.

        Codex keeps every turn as it was sent, retrieved context included,
        so a fresh thread seeded from Kestrel's own history can be far
        smaller. At the threshold the thread is therefore reset alone,
        without compacting, when a fresh seed would hold the whole session
        history and fit under the threshold (#4800, ``agent/codex_reseed``):

        * a reseed turn whose plan did not keep every loaded row compacts at
          the next turn, at any occupancy and without an estimate, and so does
          a later turn that seeds a thread the adapter replaced while the
          reset stands (#4852);
        * a thread that is back at the threshold within
          ``RESEED_GUARD_TURNS`` turns of a reset without compaction
          compacts without an estimate, so the two cannot alternate;
        * otherwise the seed is estimated, and an estimate that cannot be
          computed compacts as before.

        ``user_input`` is the incoming message, which the fresh seed carries.
        Ordinary availability failures log and leave the turn to proceed
        (codex's own auto-compaction remains the backstop). Original native
        control is not availability: it must stop this pre-turn gate.
        """
        if not session_id:
            return
        adapter = self._codex_adapter()
        if adapter is None:
            return
        if getattr(self, "context_manager", None) is None:
            return
        seed = adapter.thread_seed_state(session_id)
        # FACTUAL gate: codex records occupancy only for sessions it served, so
        # a high reading means codex built (and owns) this session's thread —
        # no route prediction needed.
        occ = adapter.get_thread_occupancy(session_id)
        pct = occ.get("occupancy_percent") if occ else None
        if seed.forced_compaction is not None:
            logging.warning(
                "openai:plan: compacting session %s without a reseed estimate, "
                "at %s occupancy: %s (#4800)",
                session_id, _occupancy_text(pct), seed.forced_compaction,
            )
            await self._compact_codex_session(adapter, session_id, pct)
            return
        if not isinstance(pct, (int, float)):
            return
        threshold = self._codex_compact_threshold_pct()
        if pct < threshold:
            return
        if seed.reseeded_estimate is not None and seed.reseed_turns <= RESEED_GUARD_TURNS:
            logging.warning(
                "openai:plan: the thread reset without compaction is at %.1f%% "
                "occupancy (%s of %s tokens) within %d of its turns; its reseed "
                "was estimated at %d tokens. Compacting without a new estimate "
                "(#4800)",
                pct, occ.get("used_tokens"), occ.get("window_tokens"),
                seed.reseed_turns, seed.reseeded_estimate,
            )
            await self._compact_codex_session(adapter, session_id, pct)
            return
        decision = await self._decide_codex_reseed(
            session_id, user_input, occ, pct, threshold, seed)
        if decision is None:
            await self._compact_codex_session(adapter, session_id, pct)
            return
        if decision.fits:
            adapter.reset_thread(
                session_id, reseeded_estimate=decision.estimate_tokens, reseed_plan=decision.plan)
            logging.info(
                "openai:plan: reset the thread without compacting (#4800): %s",
                decision.describe(),
            )
            return
        logging.info(
            "openai:plan: the thread cannot be reset without compacting (#4800): %s",
            decision.describe(),
        )
        await self._compact_codex_session(adapter, session_id, pct)

    async def _decide_codex_reseed(
        self, session_id: str, user_input: str, occ: dict, pct: float,
        threshold: float, seed,
    ) -> Optional[ReseedDecision]:
        """Estimate a fresh seed from the turn's own history load (#4800).

        With a recorded plan the load is the whole session back to its last
        compaction summary, bounded by that plan's history allocation in
        tokens (#4852). Without one the check compacts whatever the load, so
        the ordinary row window is read for the log line.

        Returns None, after logging why, when the estimate cannot be
        computed: the caller then compacts as before (rv-4800-1 Q1).
        """
        plan, plan_missing = recorded_history_plan(seed)
        try:
            history = await load_context_history(
                self.privacy_agent.get_conversation_history,
                session_id=session_id,
                bound=None if plan is None else self.context_manager.reseed_history_bound(plan),
            )
            estimate = await self.context_manager.estimate_fresh_seed(
                history, session_id=session_id, query=user_input, plan=plan,
            )
            return decide_reseed(
                used_tokens=occ.get("used_tokens"),
                window_tokens=occ.get("window_tokens"),
                occupancy_percent=pct,
                threshold_pct=threshold,
                estimate=estimate,
                plan=plan,
                plan_missing=plan_missing,
                measured_fixed_tokens=seed.measured_fixed_tokens,
                instructions_tools_tokens=seed.instructions_tools_tokens,
            )
        except Exception as e:  # noqa: BLE001 - any failure compacts, as ruled (rv-4800-1 Q1)
            if is_execution_control_error(e):
                raise
            logging.warning(
                "openai:plan: the reseed estimate could not be computed at "
                "%.1f%% occupancy (%s); compacting as before (#4800)",
                pct, e, exc_info=not isinstance(e, SeedEstimateUnavailable),
            )
            return None

    async def _compact_codex_session(
        self, adapter, session_id: str, pct: Optional[float],
    ) -> None:
        """Compact the session durably, then reset its codex thread."""
        try:
            # Scope to THIS session so the summary marker lands in the same
            # session-filtered history the fresh codex thread will reseed from.
            # force=True: occupancy is already over threshold, so don't let the
            # message-count heuristic bail (high-token sessions can cross the
            # line with relatively few, very large messages/tool outputs —
            # codex review r3). Smaller preserve_recent so few-message sessions
            # still have >=3 older messages to summarize while keeping recent
            # turns verbatim.
            result = await self.context_manager.compact_session(
                self.llm_service,
                preserve_recent=6,
                force=True,
                session_id=session_id,
            )
        except Exception as e:  # noqa: BLE001 - ordinary availability is optional
            if is_execution_control_error(e):
                raise
            logging.warning(
                "openai:plan auto-compaction failed at %s occupancy: %s",
                _occupancy_text(pct), e, exc_info=True,
            )
            return
        if isinstance(result, dict) and result.get("success"):
            adapter.reset_thread(session_id)
            logging.info(
                "openai:plan: Kestrel compacted at %s codex-thread "
                "occupancy (saved %s tokens, %s msgs) and reset the thread to "
                "reseed the compacted history (#1844 Stage 2)",
                _occupancy_text(pct), result.get("tokens_saved"),
                result.get("messages_compacted"),
            )
        else:
            reason = result.get("reason") if isinstance(result, dict) else "unknown"
            logging.info(
                "openai:plan: compaction at %s occupancy not applied (%s)",
                _occupancy_text(pct), reason,
            )

    def _codex_reseed_history_bound(self, session_id: Optional[str]):
        """What bounds this turn's history read, when it seeds a reset thread (#4852).

        After a reset without compaction the turn that seeds the fresh Codex
        thread reads the whole session back to its last compaction summary,
        bounded by the allocation of the plan the reset was decided with, as
        the pre-turn estimate read it: one loader and one counter (rv-4800-1
        Q1.1). While that reset stands, so does the turn after a drop of the
        session's thread, bounded by the session's latest plan. The route is
        not predicted, so the turn reads this way whichever provider serves
        it, and recording its plan spends the read. Every other turn reads the
        ordinary row window, and gets None.
        """
        if not session_id:
            return None
        adapter = self._codex_adapter()
        if adapter is None:
            return None
        plan = adapter.thread_seed_state(session_id).reseed_history_plan
        if plan is None:
            return None
        return self.context_manager.reseed_history_bound(plan)

    def _note_codex_history_plan(self, session_id: Optional[str], context_result) -> None:
        """Hand the turn's history plan to the Codex adapter (#4800).

        The adapter records it with the thread the turn reaches, where the
        next pre-turn check reads it (rv-4800-2 Q2.1).
        """
        if not session_id:
            return
        adapter = self._codex_adapter()
        if adapter is not None:
            adapter.note_history_plan(session_id, context_result.history_plan)

    async def _process_input_traced_locked(
        self,
        user_input: str,
        model_override: str,
        session_id: str,
        _otel_span,
        include_memories: bool = True,
        *,
        system_prompt_addendum: Optional[str] = None,
        system_prompt_budget_bytes: Optional[int] = None,
        anchored_doctrine=None,
        signal_wake: Optional[dict] = None,
        invocation_context: Optional[LLMInvocationContext] = None,
        wake_reply: Optional[WakeReplyReceipt] = None,
    ) -> str:
        """Inner process_input logic wrapped in an OTEL span.

        Caller MUST hold the turn lifecycle (CONVERSATION lock). Exposed
        as a separate method so streaming's command-delegation path can
        invoke this directly while the streaming generator already holds
        the lifecycle, avoiding a self-deadlock against a non-reentrant
        asyncio.Lock."""
        # Record THIS turn's session so tools that must scope to the active
        # conversation (read_attachment, request_restart's origin capture) have
        # an authoritative value — the tool-call `session_id` arg is
        # model-controlled and usually omitted. Mirrors the streaming path
        # (streaming.py); the turn-lifecycle lock serializes turns per agent, so
        # this plain attribute is safe per-turn (#1662 / #1809).
        self._active_session_id = session_id

        # Prompt injection detection (log-only, does not block)
        check_prompt_injection(user_input)

        # #2674 finding 2: snapshot the enabled POST_RESPONSE hook set at TRUE
        # turn start — BEFORE USER_PROMPT_SUBMIT — the same way the streaming path
        # does (agent/streaming.py). The completion audit below runs EXACTLY this
        # set (pinned to its turn-start modes) via ``_fire_post_response_hook``, so
        # a tool that registers / enables / disables a POST_RESPONSE hook mid-turn
        # cannot change what enforces on THIS turn (the transition takes effect
        # next turn). Capturing BEFORE USER_PROMPT_SUBMIT closes the fail-open a
        # post-hook capture left: a USER_PROMPT hook that unregisters / disables
        # the strict audit could otherwise turn the gate OFF for the very turn it
        # was pinned at start of. The turn-lifecycle lock serializes turns, so
        # nothing else mutates the registry between here and the audit. The
        # streaming ``!continue`` / command-fall-through delegation re-enters this
        # method and snapshots here — one snapshot per path, no double capture.
        audit_hook_snapshot = _snapshot_post_response_hooks(self.hooks_manager)
        # #2674 findings 4 & 5: derive the enforcing (fail-closed) flag from the
        # SAME turn-start snapshot the completion audit runs, so the non-streaming
        # path gates its raw side channels (durable observability preview below,
        # the STOP hook's tool payload) exactly as the streaming ``buffer_audit``
        # does. Independent of the eventual verdict — an enforcing audit buffers
        # the turn whether it ends ALLOW, MODIFY, ASK, or DENY.
        #
        # #2674 finding 1: read the enforcement flag CAPTURED in the snapshot at
        # true turn start (before USER_PROMPT_SUBMIT), NOT a fresh live read — the
        # same lockstep guarantee the streaming ``buffer_audit`` relies on, so a
        # USER_PROMPT mode flip cannot desync this gate from the pinned completion
        # verdict. (This computation already precedes USER_PROMPT_SUBMIT, but
        # sourcing it from the snapshot makes the invariant structural.)
        audit_enforcing = any(
            enforcing for _h, _mode, enforcing in audit_hook_snapshot
        )

        # Fire USER_PROMPT_SUBMIT hook
        if self.hooks_manager:
            hook_input = HookInput(
                session_id=session_id or "",
                hook_event_name=HookEvent.USER_PROMPT_SUBMIT.value,
                user_message=user_input,
            )
            hook_output = await self.hooks_manager.execute_hooks(
                HookEvent.USER_PROMPT_SUBMIT, hook_input
            )
            # DENY and ASK both block the prompt (F038): an ASK on
            # USER_PROMPT_SUBMIT gates the turn behind approval, so it
            # must not fall through and run.
            blocked = evaluate_blocking_decision(hook_output)
            if blocked is not None:
                return f"[Input rejected: {blocked.reason}]"
            # The manager applies updated_input to hook_input.tool_input;
            # check if hooks modified the user_message via that path.
            if hook_input.tool_input and "user_message" in hook_input.tool_input:
                user_input = hook_input.tool_input["user_message"]

        # Pre-turn state blocks: the always-on operational block (#1571 —
        # restart events, codex declines, active todos, recent strategy
        # decisions) and the opt-in [preturn_state] snapshot (epic #1290,
        # D3), put ahead of the caller's addendum so they ride the same
        # budget-aware injection path as the constitutional canary, which
        # stays last. process_input_streaming runs the same preparation
        # (#3900). Best-effort: never blocks the turn.
        from kestrel_sovereign.agent.preturn_state import (
            prepare_turn_state_addendum,
        )

        system_prompt_addendum = await prepare_turn_state_addendum(
            self, system_prompt_addendum
        )

        # #1844 Stage 2: Kestrel-owned compaction for openai:plan. If codex's
        # server-side thread occupancy has crossed the threshold, compact our
        # (durable) history and reset the codex thread now — BEFORE assembling
        # this turn's context — so the fresh thread reseeds the compacted view
        # rather than letting codex auto-compact opaquely. Gated on the codex
        # adapter's own recorded occupancy (not route prediction). Best-effort.
        await self._maybe_compact_codex_thread(session_id, user_input)

        # Use unified ContextManager for token-aware context assembly
        # This handles: system prompt, episodes, memories, RAG, history
        #
        # IMPORTANT: We build context BEFORE storing the user message so that
        # the memory retriever doesn't find the current message and present it
        # as a pre-existing memory. The user message is stored after context
        # assembly (below).
        constitution = await self._get_governing_constitution()

        # FAIL CLOSED (#2463 review): `_get_governing_constitution()` returns
        # error-sentinel strings ("Error: ...") when the anchored constitution
        # cannot be retrieved/anchored. Those are non-empty strings but NOT a
        # constitution body — proceeding would send the model the error text in
        # place of the governing constitution. Refuse the turn rather than issue
        # the model call, matching the signal dispatcher and streaming path.
        if isinstance(constitution, str) and constitution.lstrip().startswith("Error:"):
            logging.error(
                "process_input refused: _get_governing_constitution returned an "
                "error sentinel (%s); not issuing the model call without a "
                "governing constitution.",
                constitution,
            )
            return (
                "I cannot continue this turn safely: my governing constitution "
                "could not be loaded. Please verify system integrity."
            )

        # A sender identity record change is shown here, where the turn reads
        # the history its model call is built from, and nowhere earlier: a
        # turn that ends at bootstrap, at a ``!command`` or at a refusal above
        # never shows the notice to the model, so it must not mark the change
        # as shown (#4586).
        await show_record_change_on_turn(self, session_id=session_id)

        try:
            history = await load_context_history(
                self.privacy_agent.get_conversation_history,
                session_id=session_id,
                bound=self._codex_reseed_history_bound(session_id),
            )
            logging.debug(
                "Conversation history loaded: count=%d session_scoped=%s",
                len(history),
                session_id is not None,
            )
        except DecryptionError as e:
            logging.error(f"DecryptionError retrieving history: {e}")
            # Return empty history but allow query to proceed
            history = []
            # Re-raise to let caller handle (enters safe mode after multiple failures)
            raise

        # Check if episode creation is needed using dual thresholds:
        # - Every 15 user messages (interaction-based)
        # - Or when a 30-min time gap is detected (temporal)
        # Snapshot message IDs before episode creation to avoid races
        session_msg_count = len([m for m in history if m.get('role') == 'user'])
        episode_threshold = int(os.environ.get("KESTREL_EPISODE_THRESHOLD", "15"))
        if session_msg_count > 0 and session_msg_count % episode_threshold == 0:
            snapshot_ids = [m.get('id') for m in history if m.get('id')]
            logging.debug(f"Episode threshold hit ({session_msg_count} msgs), snapshot {len(snapshot_ids)} IDs")
            await self.context_manager.create_episode_if_needed(session_msg_count)

        # Build full context with token budget management
        # Pass the session-filtered history so context_manager uses it
        # Fetch active reflection guidance to inject into LLM prompt
        reflection_guidance = None
        reflection_feature = self.features.get("ReflectionFeature")
        if reflection_feature:
            try:
                reflection_guidance = await reflection_feature.get_active_guidance()
                if reflection_guidance:
                    logging.info(f"Reflection: {len(reflection_guidance)} active guidance items for prompt")
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logging.warning(f"Failed to fetch reflection guidance: {e}")

        # Resolve the exact schemas before planning so wrapper/tool accounting
        # and final pruning describe the same payload sent below.
        feature_tools = self._build_all_tools()
        effective_model = model_override or await self.check_solvency()
        force_local_only = not self.privacy_agent.privacy_config.allows_cloud_llm()
        prepare_attempts = TurnPrompt.supports_dispatchers(getattr(self.llm_service, "generate_with_messages", None))
        extension_prefix = TurnPrompt.snapshot_prefix(self.extension)
        context_result = await self.context_manager.build_context(
            extension_prefix=extension_prefix,
            query=user_input,
            constitution=constitution,
            include_briefing=not self._session_briefed,
            include_memories=include_memories,
            include_rag=True,
            privacy_mode=self._privacy_mode.value,
            conversation_history=history,
            reflection_guidance=reflection_guidance,
            system_prompt_addendum=system_prompt_addendum,
            system_prompt_budget_bytes=system_prompt_budget_bytes,
            anchored_doctrine=anchored_doctrine,
            tools=feature_tools,
            prepare_attempts=prepare_attempts,
            prepare_turn_model=not prepare_attempts and not force_local_only,
            force_local_only=force_local_only,
            model_override=effective_model,
            # Span attribution only (#2940): memory retrieval's answerability
            # judge issues its own LLM call, and this is the only place the
            # turn's session is in scope to name it. History filtering is
            # already done — ``conversation_history`` above is the session's.
            session_id=session_id,
        )
        from kestrel_sovereign.agent.context_stages import dropped_history_metadata
        from kestrel_sovereign.agent.pinned_summary import (
            pinned_summary_metadata,
            unprepared_call_recorder,
        )
        from kestrel_sovereign.agent.semantic_recall import (
            persistence_dependency_metadata,
        )

        semantic_recall_metadata = persistence_dependency_metadata(
            getattr(context_result, "semantic_recall_dependencies", ())
        )
        set_current_invocation_context(context_result)
        self._note_codex_history_plan(session_id, context_result)

        # B / #1309 + C / #1311: degraded-mode fail-closed.
        # ``build_context`` returns ``degraded_mode=True`` when (1) the
        # measured mandatory governance floor (#1309) doesn't fit the
        # model window, or (2) the durable-salvage write (#1311) fails
        # or the conv_store is unreachable while salvage is enabled.
        # In both cases the LLM call MUST NOT proceed — Emma's
        # 2026-05-20 hardening invariant. Surface the warnings to the
        # caller and return a refusal response rather than building
        # a prompt and hitting the model.
        # Explicit ``is True`` so MagicMock-returning test fixtures
        # don't trip the gate inadvertently.
        if getattr(context_result, "degraded_mode", False) is True:
            warn_text = " | ".join(context_result.warnings or ["context build degraded"])
            self._last_context_warnings = context_result.warnings or []
            self._last_context_summary = context_result.budget_summary
            logging.error(
                "DEGRADED MODE on LLM-bound build_context — refusing to "
                "issue the model call. Warnings: %s",
                warn_text,
            )
            return (
                "I cannot continue this turn safely: the context window "
                "is in a degraded state. Details: "
                f"{warn_text}"
            )

        self._session_briefed = True

        # Log budget usage for monitoring and store for API access
        self._last_context_warnings = context_result.warnings or []
        self._last_context_summary = context_result.budget_summary
        # Constitutional-injection tracking is published by
        # ContextManager.build_context via a ContextVar so concurrent
        # dispatches don't race; the SignalDispatcher reads via
        # `get_current_injection_tracking()` rather than a shared
        # agent attribute (codex round-14 P2 catch).
        if context_result.warnings:
            for warning in context_result.warnings:
                logging.warning(f"Context warning: {warning}")

        # Log context details at INFO level for visibility
        logging.info(
            f"[CONTEXT] Built: {context_result.total_tokens} tokens, "
            f"{len(context_result.messages)} history msgs, "
            f"{context_result.episode_count} episodes, "
            f"{context_result.memory_count} memories, "
            f"{context_result.rag_chunks} RAG chunks"
        )
        # Log system prompt length for debugging memory access issues
        logging.debug(f"[CONTEXT] System prompt length: {len(context_result.system_prompt)} chars")

        # Build user prompt. `context` carries the per-turn retrieved content
        # (memories + RAG) — kept OUT of the system message so the system prefix
        # is stable across turns and prompt caches can hit (see issue #703).
        wrapped_user = wrap_user_input(user_input)
        prompt = self.user_prompt_template.format(
            context=context_result.dynamic_user_context,
            query=wrapped_user
        )

        # Canonical/transport split (#1402): persist the raw wrapped user
        # turn as ``content`` and the rendered prompt (memories + RAG
        # baked in) as ``rendered_content``, the record of what was sent.
        # History rebuilds a past turn from ``content`` with an empty context
        # (``project_conversation_message``), so recalled text is not sent
        # again on every later turn. Search, audit, UI and memory ingestion
        # read clean user speech from ``content`` too.
        # A COGNITION signal wake (e.g. the restart.completed post-restart
        # verification) arrives here with its rendered instruction template in
        # the user-prompt position, so it persists as a ``user`` turn. Tag it
        # with ``signal_wake`` so the transcript renderer collapses it to a
        # compact "Autonomous wake" chip on reload instead of printing the raw
        # internal instruction block — matching the live path, which shows only
        # the wake's response bubble and never the prompt. rendered_content is
        # untouched, so LLM replay + cache stability are unaffected. Every other
        # turn is stamped as opened by a person, the positive evidence a later
        # session-less turn needs before it joins this session (#3654).
        user_meta = {
            "sent_form": True,
            **semantic_recall_metadata,
            **pinned_summary_metadata(context_result),
            **dropped_history_metadata(context_result),
            **turn_opener_metadata(signal_wake, sender=current_turn_sender()),
        }
        user_message_id = None
        try:
            user_message_id = await self.privacy_agent.add_conversation(
                "user", wrapped_user,
                metadata=user_meta,
                session_id=session_id,
                rendered_content=prompt,
            )
        except DecryptionError:
            logging.warning("DecryptionError storing user input - continuing in degraded mode")

        force_local_only = not self.privacy_agent.privacy_config.allows_cloud_llm()
        attempt_prompt = TurnPrompt.for_context(self, context_result, extension_prefix, session_id)
        system_prompt = extension_prefix + (
            context_result.system_prompt if attempt_prompt else self._assemble_post_build_system_prompt(
                context_result.system_prompt, context_result, user_prompt=prompt,
            )
        )

        # ``feature_tools`` was snapshotted before context planning so the
        # plan and provider call cannot observe different registry states.

        # Log tool availability via A2A ObservabilityStore
        tool_names = [t['function']['name'] for t in feature_tools] if feature_tools else []
        await self.observability_store.log_metric(
            agent_name=self.did,
            metric_name="feature_tools_built",
            metric_value=len(feature_tools),
            metadata={
                "tool_names": tool_names,
                "model": effective_model,
            }
        )

        # Start timing LLM call
        llm_start = time.time()
        llm_event_id = await self.observability_store.log_tool_call(
            agent_name=self.did,
            tool_name="llm_generate",
            metadata={
                "model": effective_model,
                "tools_count": len(feature_tools) if feature_tools else 0,
                "force_local_only": force_local_only,
                "history_messages": len(context_result.messages),
            }
        )

        # Build full messages array for multi-turn conversation
        # Format: [system, ...history, user]
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(context_result.messages)  # Add conversation history
        messages.append({"role": "user", "content": prompt})

        operator_turn = None
        if attempt_prompt is None:
            operator_turn = await inject_operator_turn(
                self, messages, context_result, session_id, effective_model, force_local_only
            )

        logging.debug(f"[CONTEXT] Sending {len(messages)} messages to LLM (1 system + {len(context_result.messages)} history + 1 user)")

        # #2530: the operator notice is INJECTED but not yet delivered. An
        # inline system notice is ephemeral by construction (#2009), so it is
        # only beyond loss once the provider has accepted the request — i.e.
        # once this call returns. Anything that throws between here and there
        # loses it, so it settles failed/cancelled and the producer requeues
        # it for the next turn instead of recording a delivery that never
        # happened.
        try:
            # Generate response with full conversation context. ``session_id``
            # threads through to stateful adapters (e.g. CodexAdapter), letting
            # them anchor on ``previous_response_id`` and preserve encrypted
            # reasoning across turns. #806 / #821.
            #
            # ``tool_executor`` is required by adapters that run an inline tool
            # loop inside one LLM turn (the codex app-server's
            # ``item/tool/call`` RPC is the current consumer). Without it,
            # openai:plan hard-fails when tools are advertised. Stateless
            # adapters (anthropic, openai:api) ignore the callable, so passing
            # it unconditionally is safe and keeps the non-streaming path
            # parity with the streaming path (orchestrator_engine:1836).
            # #2614: resolve the per-request correlation identity for THIS turn.
            # Explicit ``invocation_context`` wins; otherwise fall back to the
            # legacy ``set_observability_context`` ambient state, with the explicit
            # ``session_id`` filling an empty session slot. Shared helper so the
            # streaming path agrees on precedence.
            resolved_context = resolve_turn_invocation_context(
                self.llm_service, invocation_context, session_id
            )
            budgeted_plan_model = getattr(context_result, "budgeted_plan_model", None)
            if isinstance(resolved_context, LLMInvocationContext) and isinstance(budgeted_plan_model, str):
                resolved_context = _replace_dataclass(resolved_context, budgeted_plan_model=budgeted_plan_model)
            # #2674 finding 3: under an enforcing (fail-closed) POST_RESPONSE audit
            # the assistant prose is withheld pending the verdict, so the main
            # provider call's raw prompt/response must not land in durable llm_calls
            # telemetry or the OTel LLM span before that verdict (and, on DENY,
            # never). Carry the content-redaction flag on the FROZEN per-turn context
            # (never global state); it also covers the follow-up tool-synthesis calls
            # in ``_handle_orchestrator_response`` that reuse ``resolved_context``.
            if audit_enforcing and isinstance(resolved_context, LLMInvocationContext):
                resolved_context = _replace_dataclass(
                    resolved_context, redact_content=True
                )
            # #3552: the same inactivity bound as every other orchestrator
            # call, so a local model that never answers fails the turn rather
            # than holding its lock indefinitely.
            response = await OrchestratorEngineMixin._generate_with_messages_bounded(
                self,
                executor_session_id=session_id or "",
                messages=messages,
                force_local_only=force_local_only,
                model_override=effective_model,
                tools=feature_tools if feature_tools else None,
                session_id=session_id,
                keep_trailing_system=bool(operator_turn and operator_turn.keep_trailing_system),
                invocation_context=resolved_context,
                **({"prepare_attempt": attempt_prompt.prepare} if attempt_prompt else {}),
            )
        except BaseException as exc:
            if operator_turn is not None:
                await operator_turn.settle_interrupted(exc)
            raise
        if operator_turn is not None:
            await operator_turn.settle_delivered()

        # Log LLM response timing
        llm_duration = int((time.time() - llm_start) * 1000)
        has_tool_calls = isinstance(response, LLMResponse) and response.has_tool_calls

        logging.info(f"[AGENTIC] LLM response: type={type(response).__name__}, has_tool_calls={has_tool_calls}, tool_count={len(response.tool_calls) if has_tool_calls else 0}")
        if has_tool_calls:
            logging.info(f"[AGENTIC] Tool calls: {[tc.name for tc in response.tool_calls]}")
        elif isinstance(response, LLMResponse) and response.content:
            logging.debug(
                "[AGENTIC] LLM returned text (no tool calls): chars=%d",
                len(response.content),
            )

        await self.observability_store.log_tool_response(
            event_id=llm_event_id,
            success=True,
            duration_ms=llm_duration,
        )

        # Log tool call details if present, or error if LLM ignored function calling
        if has_tool_calls:
            for tc in response.tool_calls:
                await self.observability_store.log_tool_call(
                    agent_name=self.did,
                    tool_name=f"llm_tool_call:{tc.name}",
                    metadata={"arguments": tc.arguments}
                )
        elif isinstance(response, LLMResponse) and response.content and "!" in response.content:
            # LLM output text commands instead of using function calling.
            # #2674 finding 5: ``content_preview`` copies the raw assistant
            # response verbatim into DURABLE observability — before the
            # POST_RESPONSE verdict exists. Under an enforcing (fail-closed) audit
            # the whole turn is withheld pending that verdict, so writing an
            # unaudited preview here would leak exactly what the buffer withholds
            # (and survive even a DENY). Redact the preview to a content-free
            # diagnostic in that mode; advisory / no-audit turns keep the preview
            # (the operator diagnostic for "model ignored function calling").
            content_preview = (
                f"[redacted: {len(response.content)} chars withheld pending audit]"
                if audit_enforcing
                else response.content[:200]
            )
            await self.observability_store.log_error(
                agent_name=self.did,
                error_type="tool_calling_ignored",
                error_message="LLM output contains '!' but no tool_calls - model may be ignoring function calling",
                metadata={
                    "content_preview": content_preview,
                    "model": effective_model,
                    "tools_passed": len(feature_tools) if feature_tools else 0,
                }
            )

        # Handle tool calls if present (A2A pattern). ``stop_tool_results``
        # is populated in place by ``_execute_tool_batch`` so the STOP
        # HookInput below carries the same tool envelopes the LLM saw —
        # mirrors the streaming path and gives per-turn subscribers
        # (e.g. kestrel-feature-reflection #1238) everything they need
        # without a round-trip through storage.
        stop_tool_results: list = []
        response_text = await self._handle_orchestrator_response(
            response=response,
            feature_tools=feature_tools,
            system_prompt=system_prompt,
            force_local_only=force_local_only,
            effective_model=effective_model,
            user_message=prompt,  # Pass original user message for subagent context
            session_id=session_id,
            tool_results=stop_tool_results,
            invocation_context=resolved_context,
            # #2841: the same budgeted history this turn's FIRST provider call
            # sent. Without it the post-tool continuation answered from a blank
            # conversation while the first call had full context.
            conversation_history=context_result.messages,
            **({"prepare_attempt": partial(attempt_prompt.prepare, governance_only=True)}
               if attempt_prompt else unprepared_call_recorder(context_result)),
        )

        # #2675: assemble the SAME tool/narration evidence the streaming path
        # hands POST_RESPONSE so the deterministic narration check
        # (ResponseAuditHook / #1042 layer 3) sees identical inputs on both
        # transports. Non-streaming previously fired the hook with only
        # ``response_text``, so ``pre_tool_prose`` / ``tool_calls`` /
        # ``tool_results`` were all ``None`` and the same dishonest
        # "tool succeeded" narration streaming catches silently no-op'd here.
        #
        # ``stop_tool_results`` is the multi-iteration envelope list the
        # orchestrator accumulated in place (``{tool_call_id, name, arguments,
        # result}`` per dispatch, ordered by execution across every iteration).
        # Derive the LLM-shaped ``tool_calls`` from it (``id``/``name``/
        # ``arguments``) so calls and results line up by index — the SAME
        # derivation the STOP hook below reuses (built once here).
        stop_tool_calls = (
            [
                {
                    "id": env.get("tool_call_id"),
                    "name": env.get("name"),
                    "arguments": env.get("arguments"),
                }
                for env in stop_tool_results
            ]
            if stop_tool_results
            else None
        )
        # Non-streaming equivalent of streaming's ``pre_tool_prose``: the text
        # the model emitted in the SAME completion as its (first) tool calls —
        # what it "said it was about to do" BEFORE observing any tool result.
        #
        # Two shapes reach here, mirroring the two ways a turn can dispatch a
        # tool:
        #
        # * Orchestrator-dispatched (``response.tool_calls`` present): the
        #   pre-tool prose is exactly ``response.content`` on the INITIAL
        #   response. ``_handle_orchestrator_response`` reassigns its own local
        #   ``response``, leaving this scope's ``response`` the pre-tool one.
        # * Inline-executed (codex/openai:plan): the adapter runs kestrel tools
        #   inline and returns ``tool_calls=None`` with the calls on
        #   ``executed_tool_calls`` — so ``has_tool_calls`` is False even though
        #   ``stop_tool_results`` is populated. Here ``response.content`` is the
        #   FULL turn (pre- AND post-tool synthesis), NOT a pre-tool snapshot, so
        #   using it would feed the narration check post-tool text it must not
        #   see. Instead read the marker-bound snapshot the adapter preserved on
        #   ``response.pre_tool_prose`` (#2675) — the streaming path snapshots the
        #   same boundary. Absent (non-codex inline path, or a tool that fired
        #   before any prose) → ``None``; we never invent a boundary.
        #
        # A no-tool turn has no pre/post split (streaming passes ``None`` too).
        # ``analyze_narration`` no-ops on empty prose or empty results.
        if has_tool_calls:
            pre_tool_prose = response.content
        elif stop_tool_results:
            pre_tool_prose = getattr(response, "pre_tool_prose", None)
        else:
            pre_tool_prose = None

        # Fire POST_RESPONSE hooks (e.g., response audit). #2674: route through
        # the SHARED, fail-closed ``_fire_post_response_hook`` — the same gate
        # the streaming path uses — instead of the open-coded DENY-only check
        # this replaced. That old check honored DENY but let ASK / provider
        # failure / timeout fall THROUGH to the raw text (fail-OPEN): an
        # enforcing approval hook returning ASK released unaudited output. It
        # also read the LIVE registry at fire time, so a tool that enabled /
        # disabled / registered a POST_RESPONSE hook mid-turn changed what
        # enforced. ``_fire_post_response_hook`` blocks on DENY *and* ASK (via
        # ``evaluate_blocking_decision``) and runs the turn-start
        # ``audit_hook_snapshot`` pinned to its turn-start modes, so this path —
        # and the streaming ``!continue`` / fall-through delegation that reaches
        # it — obeys the identical fail-closed + snapshot contract. The returned
        # ``_PostResponseText`` carries an explicit ``denied`` verdict the
        # streaming command wrapper reads to decide whether to release parts.
        response_text = await self._fire_post_response_hook(
            response_text, session_id,
            pre_tool_prose=pre_tool_prose,
            tool_calls=stop_tool_calls,
            tool_results=stop_tool_results or None,
            hook_snapshot=audit_hook_snapshot,
            user_message=user_input,
        )

        # Keep the same actual tool receipts as streaming history. An enforcing
        # audit releases only reviewed text, so its raw tool side channels must
        # remain absent from both history and STOP, even on ALLOW.
        assistant_message_id = await self._persist_assistant_conversation(
            response_text,
            session_id=session_id,
            metadata={
                **(semantic_recall_metadata or {}),
                **({"tool_results": stop_tool_results}
                   if stop_tool_results and not audit_enforcing else {}),
            } or None,
            response=response,
            wake_reply=wake_reply,
        )

        # Post-response memory pipeline:
        # Phase 1 (sync): Emotional tagging — CPU-bound, safe inline
        # Phase 2 (async): Temporal analysis + associative linking — background
        await self._post_response_pipeline(
            user_message_id=user_message_id, assistant_message_id=assistant_message_id,
        )

        # Fire STOP hook (response cycle complete).
        #
        # STOP HookInput carries the turn's user message, the final visible
        # assistant text, and (when applicable) tool_calls + tool_results
        # so per-turn subscribers — e.g. the kestrel-feature-reflection
        # `on_stop` handler for #1238 — don't have to round-trip through
        # storage to reconstruct the turn that just completed. Mirrors
        # the streaming path's STOP fire in agent/streaming.py.
        if self.hooks_manager:
            # ``stop_tool_calls`` was derived above (before the POST_RESPONSE
            # fire) from the accumulated ``stop_tool_results`` envelopes so
            # multi-iteration tool flows (model calls A, sees the result, then
            # calls B) produce a payload where tool_calls and tool_results line
            # up by index — building from ``response.tool_calls`` alone would
            # only capture the first iteration (codex review on the initial
            # enrichment). #2675 reuses that single derivation for both hooks.
            # #2674 finding 4: mirror the streaming path's STOP-payload nulling.
            # A STOP hook is an ARBITRARY subscriber (e.g. the reflection
            # ``on_stop`` handler) that may persist or emit its HookInput. Under
            # an enforcing (fail-closed) POST_RESPONSE audit ``tool_calls`` /
            # ``tool_results`` carry raw, unaudited tool envelopes — ids,
            # arguments, full result payloads incl. tool exception strings — the
            # audit never saw and, on a DENY, explicitly rejected. ``response_text``
            # is already the reviewed release (block message on DENY). Null BOTH
            # on every verdict so the non-streaming / ``!continue`` path leaks
            # nothing through the STOP side channel that the streaming path drops.
            # Advisory / no-audit turns keep the full STOP payload.
            stop_hook_tool_calls = None if audit_enforcing else stop_tool_calls
            stop_hook_tool_results = (
                None if audit_enforcing else (stop_tool_results or None)
            )
            hook_input = HookInput(
                session_id=session_id or "",
                hook_event_name=HookEvent.STOP.value,
                user_message=user_input,
                response_text=response_text,
                tool_calls=stop_hook_tool_calls,
                tool_results=stop_hook_tool_results,
            )
            await self.hooks_manager.execute_hooks_parallel(
                HookEvent.STOP, hook_input
            )

        # Record response length on OTEL span (privacy: no content)
        if _otel_span:
            _otel_span.set_attribute("agent.response_length", len(response_text))

        return response_text

    def _privacy_blocks_background_memory(self) -> bool:
        """Single privacy gate for all post-response/background memory work.

        Returns ``True`` when the active privacy mode forbids deriving any
        durable record from raw chat content. Both the non-streaming and the
        streaming response paths consult this one predicate before running the
        post-response pipeline, so emotional tagging, temporal pattern
        detection, associative concept linking, and the graph/embedding writes
        they perform can never touch EPHEMERAL or ISOLATED input.

        - EPHEMERAL (``storage="none"``): nothing is stored anywhere, so no
          derived state may be created either.
        - ISOLATED (``storage="temp"``): only a temporary session buffer is
          allowed; durable derived records (graph nodes, temporal patterns,
          embeddings) are forbidden.
        - DEIDENTIFIED (``storage="deidentified"``): raw, un-deidentified input
          must never reach these analyzers.

        Modes that permit persistent storage (NORMAL, PUBLIC, ANONYMOUS) return
        ``False`` and run the pipeline normally.
        """
        privacy_agent = getattr(self, "privacy_agent", None)
        privacy_config = getattr(privacy_agent, "privacy_config", None)
        if not privacy_config:
            return False
        return bool(
            privacy_config.is_ephemeral()
            or privacy_config.uses_temp_storage()
            or privacy_config.requires_deidentification()
        )

    async def _post_response_pipeline(
        self,
        *,
        user_message_id: int | None,
        assistant_message_id: int | None,
    ) -> None:
        """
        Post-response memory tagging pipeline.

        Runs after the assistant response is stored. Split into two phases:

        Phase 1 (sync, inline): EmotionalTagger enriches both the user and
        assistant messages with sentiment/importance metadata. This is pure
        CPU-bound regex work -- no DB writes beyond a single metadata UPDATE
        per message -- so it is safe to run in the request path.

        Phase 2 (async, background): TemporalAnalyzer pattern detection and
        AssociativeLinker concept graph updates. These involve DB/graph writes
        and are fired as a background task so they never block the response.
        """
        if self._privacy_blocks_background_memory():
            privacy_config = getattr(
                getattr(self, "privacy_agent", None), "privacy_config", None
            )
            logging.debug(
                "Post-response memory pipeline skipped in private volatile mode "
                "(storage=%s)",
                getattr(privacy_config, "storage", "unknown"),
            )
            return

        if not hasattr(self, 'memory_system') or not self.memory_system:
            return

        if user_message_id is None or assistant_message_id is None:
            return  # No complete durable exchange was produced.
        if (
            type(user_message_id) is not int or user_message_id <= 0
            or type(assistant_message_id) is not int or assistant_message_id <= 0
            or user_message_id == assistant_message_id
        ):
            raise ValueError("An exchange requires distinct positive native row receipts")
        conv_store = getattr(self._raw_storage, "conversation", None)
        if conv_store is None:
            return
        try:
            messages = await conv_store.get_messages_by_ids([user_message_id, assistant_message_id])
        except Exception as error:
            if is_execution_control_error(error):
                raise
            logging.getLogger(__name__).exception("Post-response receipt lookup failed")
            return
        rows = {message["id"]: message for message in messages}
        if (
            set(rows) != {user_message_id, assistant_message_id}
            or rows[user_message_id].get("role") != "user"
            or rows[assistant_message_id].get("role") != "assistant"
        ):
            raise ValueError("Exchange receipts do not identify this agent's stored user/assistant rows")
        user_msg, assistant_msg = rows[user_message_id], rows[assistant_message_id]
        # Canonical persisted projections carry the privacy decision. Raw turn
        # text cannot replace anonymized content in derived memory.
        user_input = extract_raw_user_content(user_msg.get("content") or "")
        response_text = assistant_msg.get("content") or ""
        tag_results = {"user": None, "assistant": None}
        try:
            tag_results = await self.context_manager.memory_manager.tag_exchange(
                user_content=user_input,
                assistant_content=response_text,
                user_message_id=user_message_id,
                assistant_message_id=assistant_message_id,
                memory_system=self.memory_system,
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logging.error(f"Post-response Phase 1 (emotional tagging) failed: {e}", exc_info=True)

        # ── Phase 2: Background temporal + associative processing ───────
        # Snapshot IDs before spawning background work to avoid races
        snapshot_user_msg_id = user_message_id
        snapshot_user_metadata = dict((tag_results or {}).get("user") or {})

        async def _background_memory_processing():
            try:
                # Temporal pattern detection on recent history window
                if self.memory_system.analyzer:
                    try:
                        window = await conv_store.get_full_history_with_ids(limit=50)
                        patterns = await self.memory_system.analyzer.detect_patterns(
                            messages=window,
                            agent_id=self.agent_id,
                        )
                        if patterns:
                            await self.memory_system.analyzer.save_patterns(patterns)
                            logging.debug(f"Post-response: saved {len(patterns)} temporal patterns")
                    except Exception as e:
                        if is_execution_control_error(e):
                            raise
                        logging.error(f"Post-response temporal analysis failed: {e}", exc_info=True)

                # Associative linking + schema routing share one canonical
                # stored-message path and the real conversation row ID.
                if snapshot_user_msg_id:
                    try:
                        derived = await self.memory_system.link_and_route_message(
                            message_id=snapshot_user_msg_id,
                            content=user_input,
                            role="user",
                            metadata=snapshot_user_metadata,
                        )
                        if derived:
                            await conv_store.update_message_metadata(
                                snapshot_user_msg_id, derived
                            )
                    except Exception as e:
                        if is_execution_control_error(e):
                            raise
                        logging.error(f"Post-response memory graph processing failed: {e}", exc_info=True)

            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logging.error(f"Post-response Phase 2 (background) failed: {e}", exc_info=True)

        # Background task — named for debug visibility and owned by shutdown.
        self._track_background_task(
            _background_memory_processing(),
            name="post_response_memory_enrichment",
        )

    async def on_stripe_deposit_complete(self, session) -> None:
        """Callback for `StripeWebhookHandler.on_deposit_complete`.

        Builds an UNTRUSTED COGNITION signal envelope from the Stripe
        OnRampSession and `enqueue_signal`s it through the dispatcher.
        The HTTP webhook handler returns 200 immediately after Stripe
        signature verification; this callback runs in the handler's
        async context but doesn't block — the dispatcher's tracker
        owns the supervised cognition turn (Phase 6 of #889).

        Wired by the wallet feature at init time:
            handler.on_deposit_complete = agent.on_stripe_deposit_complete
        """
        dispatcher = getattr(self, "dispatcher", None)
        if dispatcher is None:
            logging.warning(
                "Stripe deposit complete callback fired but agent has no "
                "dispatcher; deposit %s acknowledged without cognition",
                getattr(session, "session_id", "<unknown>"),
            )
            return
        try:
            from kestrel_sovereign.signals.sources.wallet import (
                build_signal_for_deposit,
            )
            signal = build_signal_for_deposit(
                session=session, target_agent=self.did,
            )
            await dispatcher.enqueue_signal(signal)
        except Exception as e:
            # Never break the webhook handler's success path on a
            # dispatcher hiccup — Stripe's record-of-truth is the DB
            # update that already ran before this callback. Log and
            # move on; signal_log absence will surface in operator
            # dashboards as a missing entry.
            logging.error(
                "Failed to enqueue stripe.deposit_complete signal "
                "for session %s: %s",
                getattr(session, "session_id", "<unknown>"), e,
                exc_info=True,
            )

    def _provide_causation_chain(self):
        """Return the in-flight turn's causation chain in the
        already-serialized form `serialize_chain_for_metadata` produces,
        or None when no signal-driven turn is active. Wired into
        TaskManager so outbound A2A tasks (created via create_task
        during a turn) carry the lineage forward — see #905 review P1.
        """
        chain = self._get_current_chain()
        if not chain:
            return None
        # Local import to avoid pulling signals.sources into the agent
        # module's import time (circular: agent imports signals.sources
        # for source registration; sources can import agent.types).
        from kestrel_sovereign.signals.sources.a2a import (
            serialize_chain_for_metadata,
        )
        return serialize_chain_for_metadata(chain)

    def _track_background_task(self, coro, *, name: str, admission=None) -> asyncio.Task:
        """Start agent-owned background work and remove it when complete."""
        from kestrel_sovereign._async_ownership import OwnedTaskAdmission, create_owned_task

        # Keep create_task's fresh-coroutine contract: an already accepted
        # borrowed Task must not be adopted as this agent's background child.
        if not asyncio.iscoroutine(coro):
            raise TypeError("agent background publication requires a fresh coroutine")
        receipt = admission if admission is not None else OwnedTaskAdmission()
        try:
            task = create_owned_task(coro, name=name, admission=receipt)
        finally:
            if receipt.task is not None:
                receipt.task._kestrel_started_at = time.monotonic()
                self._background_tasks.add(receipt.task)
        # ``asyncio.Task`` carries no creation time, and age is what separates
        # "busy" from "wedged" when something inspects this set — the restart
        # coordinator's idle gate reports it so an operator can tell a task
        # that appeared once from one stuck for hours (#2665). Stamped at the
        # single chokepoint that owns the set, so nothing has to maintain a
        # parallel map that could outlive the task.
        def completed(done):
            self._finish_background_task(done)
        task.add_done_callback(completed)
        return task

    def _finish_background_task(self, done) -> None:
        """Idempotently harvest the exact accepted owner, callback or drain."""
        if done not in self._background_tasks:
            return
        from kestrel_sovereign._async_ownership import owned_task_error
        self._remember_shutdown_control(owned_task_error(done), retain_originals=False)
        self._background_tasks.discard(done)

    def _runtime_owner_context(self):
        """Original resident context; also used by lifecycle-owned timers.

        Durable owner heartbeat may run before READY to protect admitted boot
        work. Resident effect loops use `_track_runtime_task`'s READY barrier.
        """
        from contextvars import Context

        from kestrel_sovereign.execution_custody import (
            _CURRENT_CUSTODY,
            ExecutionAuthorityError,
            ExecutionCustody,
            current_execution_custody,
            require_execution_work,
        )
        require_execution_work(self)
        scope = self._execution_custody
        if current_execution_custody() and not isinstance(scope, ExecutionCustody):
            raise ExecutionAuthorityError("resident handoff requires original runtime custody")
        context = Context()
        if isinstance(scope, ExecutionCustody):
            context.run(_CURRENT_CUSTODY.set, (scope,))
        return context

    def _track_runtime_task(self, coro, *, name: str, admission=None) -> asyncio.Task:
        """Publish an explicit first-party resident owner, never an effect child.

        Creation requires every current admission to be live; READY publication
        checks them again. Only then does this service run under the original
        runtime generation. Ordinary `_track_background_task` children retain
        all denying ancestors and never receive this handoff.
        Resident ownership also identifies infrastructure to the idle restart
        gate. Finite work admitted by a resident remains separately tracked.

        An explicit admission receipt retains the exact accepted Task if later
        publication raises; that caller must join it before releasing storage.
        """
        from kestrel_sovereign.execution_custody import require_execution_work
        try:
            context = self._runtime_owner_context()
        except BaseException:
            coro.close()
            raise
        ready = self._runtime_publication_ready
        started = False

        async def resident():
            nonlocal started
            await ready.wait()
            require_execution_work(self)
            started = True
            return await coro

        # Do not inherit a cognition turn's caller, Hold grant or cleanup flag.
        # This context carries the SAME irreversible original runtime object;
        # it does not mint a replacement admission or refresh a generation.
        from kestrel_sovereign._async_ownership import create_owned_task
        try:
            try:
                task = create_owned_task(
                    resident(), name=name, context=context, admission=admission,
                )
            finally:
                if admission is not None and admission.task is not None:
                    # The exact accepted owner survives even if create_owned
                    # or a subsequent publication callback refuses to return.
                    admission.task._kestrel_started_at = time.monotonic()
                    admission.task._kestrel_runtime_service = True
                    self._background_tasks.add(admission.task)
        except BaseException:
            # Canonical admission closes the refused resident wrapper. Its
            # submitted operation has not entered (READY remains separate),
            # so this original publisher must close that fresh coroutine too.
            if admission is None or admission.task is None:
                coro.close()
            raise
        task._kestrel_started_at = time.monotonic()
        task._kestrel_runtime_service = True
        self._background_tasks.add(task)

        def completed(done):
            from kestrel_sovereign._async_ownership import owned_task_error
            self._remember_shutdown_control(
                owned_task_error(done), retain_originals=False,
            )
            self._background_tasks.discard(done)
            if not started:
                coro.close()

        task.add_done_callback(completed)
        return task

    async def _shutdown_background_tasks(self) -> None:
        tasks = set(self._background_tasks)
        dispatcher = getattr(self, "dispatcher", None)
        owners = getattr(type(dispatcher), "durable_owner_tasks", None)
        if callable(owners):
            tasks.difference_update(owners(dispatcher))
        if not tasks:
            self._raise_shutdown_control()
            return

        for task in tasks:
            if not task.done():
                task.cancel()

        await asyncio.gather(*tasks, return_exceptions=True)
        from kestrel_sovereign._async_ownership import owned_task_error
        for task in tasks:
            self._remember_shutdown_control(owned_task_error(task))
        self._background_tasks.difference_update(tasks)
        self._raise_shutdown_control()

    def _has_pending_llm_storage_dependents(self) -> bool:
        service = getattr(self, "llm_service", None)
        predicate = getattr(type(service), "has_pending_close_owners", None)
        return bool(callable(predicate) and predicate(service))

    async def _join_llm_storage_dependents(self) -> None:
        service = getattr(self, "llm_service", None)
        waiter = getattr(type(service), "wait_for_close_completion", None)
        if callable(waiter):
            try:
                await waiter(service)
            except BaseException as failure:
                self._remember_shutdown_control(failure)
                if not is_execution_control_error(failure) or self._has_pending_llm_storage_dependents():
                    raise

    async def _complete_durable_shutdown_continuation(
        self,
        dispatcher,
        storage,
        storage_preclose,
    ) -> None:
        """Finish dispatcher release before touching its shared storage.

        This task is created only after the bounded tail has spent its
        dispatcher guard.  It is deliberately unbounded and joinable: the
        durable dispatcher already owns a shielded, retryable release task,
        and storage cannot safely close until that task has actually finished.
        The production lifecycle owner joins this continuation before removing
        the agent or releasing its budget. It releases both resources through
        the agent's custody and then asks the serving-record gate again, since
        the shutdown that started it found them still held (#3522).
        """
        custody = self._resource_custody()

        async def release_llm() -> ReleaseOutcome:
            await self._join_llm_storage_dependents()
            service = getattr(self, "llm_service", None)
            if service is not None and callable(getattr(service, "close", None)):
                for attempt in range(2):
                    try:
                        outcome = reported_outcome(await service.close())
                        if outcome is not ReleaseOutcome.RELEASED:
                            raise RuntimeError("LLM release incomplete; borrowed storage retained")
                    except BaseException as failure:
                        self._remember_shutdown_control(failure)
                        if is_execution_control_error(failure) and self._has_pending_llm_storage_dependents():
                            # A control-bearing failed native close still owns
                            # transport/storage resources. Preserve its receipt
                            # and custody instead of reporting physical release.
                            raise
                        if not is_execution_control_error(failure):
                            if attempt == 0 and self._has_pending_llm_storage_dependents():
                                # A bounded close retained exact native tasks.
                                # Join them, then ask the idempotent close for
                                # its settled disposition; never replace them.
                                await self._join_llm_storage_dependents()
                                continue
                            raise
                    break
            # close() itself is bounded and may have started a retained native
            # client close. The explicit continuation must join that owner too.
            await self._join_llm_storage_dependents()
            return ReleaseOutcome.RELEASED

        async def release_dispatcher() -> ReleaseOutcome:
            delivered = await dispatcher.shutdown_durable_delivery()
            wait_for_owner_release = getattr(
                dispatcher, "wait_for_durable_shutdown_release", None
            )
            if not callable(wait_for_owner_release):
                outcome = _dispatcher_release_outcome(delivered)
            else:
                # A fenced first call is expected here: the wait ends it.
                outcome = reported_outcome(await wait_for_owner_release())
                if isinstance(delivered, ReleaseOutcome) and (
                    delivered is not ReleaseOutcome.RELEASED
                ):
                    outcome = delivered
            if outcome is not ReleaseOutcome.RELEASED:
                raise RuntimeError("durable dispatcher release incomplete; borrowed storage retained")
            return outcome

        async def close_storage() -> ReleaseOutcome:
            precloses = ReleaseOutcome.RELEASED
            if storage_preclose is not None:
                precloses = await self._preclose_primary_storage(storage_preclose)
            closed = await self._close_primary_storage(storage)
            return closed if precloses is ReleaseOutcome.RELEASED else precloses

        if dispatcher is not None and hasattr(dispatcher, "shutdown_durable_delivery"):
            await custody.release("signal_dispatcher", release_dispatcher)
        # A rollback may have retained an LLM which has not been closed yet.
        # Dispatcher/cognition retirement precedes that actual close; joining
        # an empty writer set is not proof of provider retirement. Both native
        # LLM settlement and close precede every borrowed storage release.
        await custody.release("llm_service", release_llm)
        # The finite prefix may also have exhausted its TaskManager slice.
        # Complete its canonical retryable store close before the common
        # primary-storage gate; retaining a name alone cannot finish cleanup.
        if custody.is_held("task_manager"):
            if self.task_manager is None or not callable(getattr(self.task_manager, "close", None)):
                raise RuntimeError("Original native task-manager owner is unavailable")
            await custody.release("task_manager", self._boot_teardown_task_manager)
        if vars(self).get("_resolved_local_host_db") is not None:
            async def release_host_db() -> ReleaseOutcome:
                await self._close_local_host_db()
                return ReleaseOutcome.RELEASED
            await custody.release("host_key_database", release_host_db)
        await custody.release("storage", close_storage)
        # A completed physical cleanup owner is not cancelled by an earlier
        # observer withdrawal. Public completion reports that retained receipt.
        self._raise_shutdown_control(control_only=True)
        self._release_serving_record()

    async def _ensure_durable_shutdown_continuation(self, dispatcher) -> asyncio.Task:
        """Return the single agent-owned dispatcher-to-storage continuation."""
        async with self._durable_shutdown_continuation_lock:
            continuation = self._durable_shutdown_continuation
            if continuation is not None and not continuation.done():
                return continuation
            if continuation is not None and not continuation.cancelled():
                # A completed successful continuation has already performed
                # its storage close.  Reuse it so a second shutdown cannot
                # duplicate that close.
                if continuation.exception() is None:
                    return continuation

            storage = self.storage
            continuation = asyncio.create_task(
                self._complete_durable_shutdown_continuation(
                    dispatcher,
                    storage,
                    _storage_preclose(storage),
                ),
                name=f"agent_durable_shutdown_continuation:{self.did}",
            )
            # Always retrieve an unjoined failure.  The task remains retained
            # for a later lifecycle retry, rather than disappearing as an
            # unobserved "Task exception was never retrieved" warning.
            def retain_terminal(task):
                from kestrel_sovereign._async_ownership import owned_task_error
                failure = owned_task_error(task)
                self._remember_shutdown_control(failure)
            continuation.add_done_callback(retain_terminal)
            self._durable_shutdown_continuation = continuation
            return continuation

    def _remember_shutdown_control(
        self, error: BaseException | None, *, retain_originals: bool = True,
        retain_cancellation: bool = False,
    ) -> None:
        """Retain all original terminal evidence in this agent's lifetime.

        This is a terminal-control inventory, not ordinary background history:
        non-control failures are still ignored unless cancellation is opted in.
        Lifecycle entries preserve existing and incoming original carriers;
        unbounded background publishers explicitly keep one strongest receipt.
        """
        if error is None or (
            not is_execution_control_error(error)
            and not (retain_cancellation and isinstance(error, asyncio.CancelledError))
        ):
            return
        # A late, stronger background receipt must not replace original
        # finite native close/admission evidence. Conversely, aggregating
        # every completed worker into that finite inventory retains an
        # unbounded history. Keep the two ownership classes separately and
        # project them without mutating either original carrier.
        channel = ("_shutdown_lifecycle_control" if retain_originals
                   else "_shutdown_background_control")
        if not retain_cancellation:
            # Ordinary finite observer C is not a native source. Explicit
            # shutdown-owned cancellation keeps its separate opt-in contract.
            error = execution_native_source_error(error)
        previous = vars(self).get(channel)
        if not retain_originals:
            # Strongest selection merges native metadata. Only PRIVATE
            # carriers may be selected for those writes; their explicit cause
            # retains one strongest source, not every completed worker.
            def private_source(source):
                if source is None or type(source) is _BackgroundShutdownControl:
                    return source
                carrier = _BackgroundShutdownControl("background native control")
                carrier.__cause__ = source
                return carrier

            previous, error = private_source(previous), private_source(error)
        setattr(self, channel, execution_terminal_error(
            previous, error, retain_originals=retain_originals,
            isolate_control_originals=retain_originals,
        ))
        lifecycle = vars(self).get("_shutdown_lifecycle_control")
        background = vars(self).get("_shutdown_background_control")
        self._shutdown_control = (
            BaseExceptionGroup("agent terminal ownership evidence", [lifecycle, background])
            if lifecycle is not None and background is not None
            and background not in tuple(_explicit_control_chain(lifecycle))
            else lifecycle if lifecycle is not None else background
        )

    def _primary_storage_retirement_pending(self) -> bool:
        """Whether primary storage still owns an unretired connection (#4000).

        Read live from the primary database: an overrunning close leaves its
        worker, or a SQLAlchemy engine's, running until it exits. Only an
        explicit ``False`` from that database counts as retired. Primary
        storage, its database or the property being missing cannot confirm
        a retirement, so it reads as pending and the overrun is raised as
        on main (#4000, fail closed).
        """
        storage = vars(self).get("_raw_storage")
        database = getattr(storage, "db", None)
        return getattr(database, "connection_retirement_pending", None) is not False

    def _record_retained_tail_close_overrun(self, owner, outcome) -> bool:
        """Classify a retained tail step that ended in a close overrun (#4000).

        ``owner`` is a durable tail step its observer stopped watching (the
        guard or the caller's deadline left it no time), retained and joined
        later. The step is classified once, by its first observer, and every
        observer gets that classification, concurrent ones included.

        It is recorded as degraded cleanup, and True is returned so the
        overrun is not raised, only when it ended in a close overrun alone, as
        ``is_close_overrun_report`` defines one, its own Task was never asked
        to cancel, and primary storage has retired its connections. While a
        worker the close left running has not retired, the overrun is raised
        as it was before #4000. An overrun that carries any other failure is
        raised too. Either way it is logged once, with its cause chain.
        """
        overruns = vars(self).setdefault(
            "_retained_tail_close_overruns", weakref.WeakKeyDictionary()
        )
        classified = overruns.get(owner)
        if classified is not None:
            return classified
        from kestrel_sovereign.storage.db.sqlite import (
            SQLiteCloseOverrunError,
            is_close_overrun_report,
        )

        error = outcome.error
        if not isinstance(error, SQLiteCloseOverrunError):
            return False
        exc_info = (type(error), error, error.__traceback__)
        if not is_close_overrun_report(error) or owner.cancelling():
            logging.warning(
                "A durable shutdown step retained past its observer ended in a "
                "close overrun that is not only an overrun; it is reported: %s",
                error,
                exc_info=exc_info,
            )
            classified = False
        elif self._primary_storage_retirement_pending():
            logging.warning(
                "A durable shutdown step retained past its observer ended in a "
                "close overrun, and primary storage has not retired the "
                "connection it left running; it is reported: %s",
                error,
                exc_info=exc_info,
            )
            classified = False
        else:
            self._durable_cleanup_degraded = True
            logging.warning(
                "A durable shutdown step retained past its observer ended in a "
                "close overrun; durable cleanup is recorded DEGRADED: %s",
                error,
                exc_info=exc_info,
            )
            classified = True
        overruns[owner] = classified
        return classified

    def _raise_shutdown_control(self, *, control_only: bool = False) -> None:
        terminal = execution_terminal_error(
            vars(self).get("_shutdown_control"), retain_originals=True,
        )
        if terminal is not None and (
            not control_only or is_execution_control_error(terminal)
        ):
            raise terminal

    async def wait_for_shutdown_completion(self, *, defer_cancellation: bool = True) -> None:
        """Join deferred durable cleanup before releasing this agent.

        Normal shutdown has no continuation because its bounded tail closes
        storage directly.  If dispatcher release outlives that guard, this
        joins the agent-owned continuation that performs the only permitted
        subsequent storage close.  ``shield`` preserves the work if an outer
        lifecycle wait is cancelled; a later owner can join the same task.
        Original native snapshot/stop Tasks retained by a finite observer guard
        are likewise joined before their terminal control is reported.
        A bounded shutdown uses a borrowed observation: caller cancellation
        leaves promptly while these original owners remain for the reaper.
        A retained tail step that ended only in a close overrun, once primary
        storage has retired its connections, is recorded as degraded cleanup
        and not raised (#4000); its other outcomes are reported as before.
        This waiter raises ``CancelledError`` only when it was cancelled
        itself. A continuation that fails, or that a third party cancels, is
        retried once: if the retry closes storage the join succeeds, and if
        it fails too, :class:`DurableShutdownContinuationError` is raised from
        the retry's failure (#4322).
        """
        retried_failure = False
        finite_outcomes: list[BaseException] = []
        observed_owners: set[asyncio.Future] = set()

        def raise_finite_control(*, control_only=False):
            terminal = execution_terminal_error(
                vars(self).get("_shutdown_control"), *finite_outcomes,
                retain_originals=True, isolate_control_originals=True,
            )
            if terminal is not None and (
                not control_only or is_execution_control_error(terminal)
            ):
                raise terminal

        async def close_context_before_report():
            _cancelled, failure = await self._close_standalone_hold_context(
                withdrawals=finite_outcomes,
            )
            if failure is not None:
                finite_outcomes.append(failure)
                self._remember_shutdown_control(failure)

        while True:
            # A finite tail guard may stop observing an original native close,
            # but cannot destroy that owner's coroutine/join. Explicit shutdown
            # completion joins those retained Tasks, without cancelling them or
            # waiting on this caller or its actual must-join ancestors.
            from kestrel_sovereign._async_ownership import (
                await_owned_task,
                owned_task_join_ancestors, owned_task_error,
            )
            current = asyncio.current_task()
            ancestors = owned_task_join_ancestors(current)
            pending = {
                owner for owner in agent_shutdown_completion_owners(
                    self, include_continuation=False,
                )
                if (not owner.done() or owner in self._durable_shutdown_tail_tasks)
                and owner is not current and owner not in ancestors
                and owner not in observed_owners
            }
            # A finite observation deadline is not a native retirement failure.
            # Join the exact accepted tail tasks, including completed tasks
            # whose terminal callback has not yet run. Only their original
            # outcomes enter the shared native-control inventory.
            if pending:
                # Whether each owner is a retained tail step is read before
                # any await. A concurrent observer that resumes first may
                # classify that step and stop retaining it; this observer
                # must still classify the same outcome the same way (#4000).
                retained_tail_steps = {
                    owner for owner in pending
                    if owner in self._durable_shutdown_tail_tasks
                }
                for owner in pending:
                    try:
                        outcome = await await_owned_task(owner, defer_cancellation=defer_cancellation)
                    except BaseException as observation:
                        finite_outcomes.append(observation)
                        raise_finite_control()
                        raise
                    observed_owners.add(owner)
                    retained_tail_step = owner in retained_tail_steps
                    overran = retained_tail_step and (
                        self._record_retained_tail_close_overrun(owner, outcome)
                    )
                    if outcome.error is not None and not overran:
                        finite_outcomes.append(outcome.error)
                    if outcome.cancellation is not None:
                        finite_outcomes.append(outcome.cancellation)
                    self._remember_shutdown_control(
                        outcome.error,
                        retain_cancellation=retained_tail_step,
                    )
                    physical = owned_task_error(owner)
                    if (overran or physical is None or is_execution_control_error(physical)
                            or isinstance(physical, asyncio.CancelledError)):
                        self._durable_shutdown_tail_tasks.discard(owner)
                    # An ordinary original failure has no native-control latch.
                    # Keep its exact completed Task for subsequent lifecycle
                    # observers; this invocation observes each owner only once.
                    # A close overrun is not a failure: the recorded degraded
                    # result stands for it, so its Task is not kept (#4000).
                continue  # Harvest any native child debt published by that owner.
            continuation = self._durable_shutdown_continuation
            if continuation is None:
                await close_context_before_report()
                raise_finite_control()
                return
            # Read before the join: only a cancellation of this waiter itself
            # raises its count while it waits (#4322).
            withdrawals_before = current.cancelling()
            try:
                await asyncio.shield(continuation)
            except asyncio.CancelledError as cancellation:
                self._remember_shutdown_control(cancellation)
                withdrew = current.cancelling() > withdrawals_before
                if withdrew or not continuation.done() or not continuation.cancelled():
                    # This waiter was cancelled: that withdrawal is its own
                    # outcome. Preserve earlier original outcomes with it.
                    # The continuation remains retained.
                    finite_outcomes.append(cancellation)
                    raise_finite_control()
                    raise
                # A third party cancelled the continuation. That is not this
                # waiter's outcome (#4322): like any other failure, only its
                # control evidence is kept, and it retries once, with that same
                # owner's native outcome as the cause if the retry fails too.
                if is_execution_control_error(cancellation):
                    finite_outcomes.append(cancellation)
                raise_finite_control(control_only=True)
                failure: BaseException = owned_task_error(continuation) or cancellation
            except Exception as exc:
                # The one existing retry can resolve an ordinary observer
                # failure. Do not turn that repaired availability error into
                # a new terminal failure after storage physically closes.
                if is_execution_control_error(exc):
                    finite_outcomes.append(exc)
                self._remember_shutdown_control(exc)
                raise_finite_control(control_only=True)
                failure = exc
            else:
                await close_context_before_report()
                raise_finite_control()
                return

            if retried_failure:
                raise DurableShutdownContinuationError(
                    "Durable shutdown continuation failed after its retry; "
                    "dispatcher release and storage close are unconfirmed"
                ) from failure

            retried_failure = True
            dispatcher = getattr(self, "dispatcher", None)
            if dispatcher is None or not hasattr(
                dispatcher, "shutdown_durable_delivery"
            ):
                raise RuntimeError(
                    "Durable shutdown continuation failed without a dispatcher "
                    "available for its required retry"
                ) from failure
            logging.warning(
                "Durable shutdown continuation failed; retrying dispatcher "
                "release and storage close before lifecycle exit",
                exc_info=(type(failure), failure, failure.__traceback__),
            )
            await self._ensure_durable_shutdown_continuation(dispatcher)

    def handoff_shutdown_to_reaper(
        self, shutdown_task: "asyncio.Future[object]"
    ) -> "asyncio.Future[None]":
        """Transfer a timed-out lifecycle join to a retained control-plane reaper.

        A durable cognition turn can legally outlive the user-facing shutdown
        deadline: its delivery lease and the storage connection it uses must
        remain with that original execution until it either commits or is
        safely retried.  Lifecycle callers nevertheless need a finite control
        plane operation so they can withdraw routing and revoke a delegated
        budget.  This method gives them one explicit handoff boundary.

        The returned coroutine *never* closes storage early.  It first joins
        the exact ``shutdown_task`` the caller already owns, then joins this
        agent's continuation (if the bounded tail created one).  An
        :class:`~kestrel_sovereign.multi_agent.agent_manager.AgentManager`
        retains that coroutine in its observable quarantine registry rather
        than awaiting it on the DELETE/restart path.
        """
        if not isinstance(shutdown_task, asyncio.Future):
            raise TypeError("shutdown reaper handoff requires an asyncio future")

        async def reap() -> None:
            originals, withdrawals = [], []
            try:
                _cancelled, failure = await await_lifecycle_task_completion(shutdown_task, withdrawals=withdrawals)
            except BaseException as error:
                failure = error
            if failure is not None:
                originals.append(failure)
            await await_agent_shutdown_completion(self, withdrawals=withdrawals, finite_errors=originals)
            from kestrel_sovereign.execution_custody import execution_finite_error
            terminal = execution_finite_error(*originals, *withdrawals,
                                               retain_originals=True, isolate_control_originals=True)
            if terminal is not None and (not isinstance(terminal, asyncio.CancelledError) or is_execution_control_error(terminal)):
                raise terminal

        return asyncio.create_task(
            reap(), name=f"agent_shutdown_quarantine_reaper:{self.did}"
        )

    def cancel_retained_remote_work(self, reason: str) -> list[str]:
        """Cancel the remote work this agent's shutdown still waits on.

        The host calls this once its shutdown budget is spent (#4028). Its
        sync service's ``stop()`` waits for a snapshot pass another task
        started; that upload can take many minutes, so the host cancels it
        rather than letting SIGKILL cut it off. Returns one description per
        cancelled pass, naming its target. Local cleanup (storage close) is
        not touched.
        """
        sync_service = getattr(self, "_sync_service", None)
        if sync_service is None:
            return []
        return sync_service.cancel_inflight_snapshots(reason)

    # Tool registry methods provided by ToolRegistryMixin:
    # - _build_feature_tools, _build_all_tools, _register_explored_feature_tools
    # - _maybe_evict_direct_tools, _build_features_prompt_section

    # Orchestrator engine methods provided by OrchestratorEngineMixin:
    # - _execute_tool_with_hooks, _handle_orchestrator_response
    # - _handle_orchestrator_response_streaming, _prune_orchestrator_messages

    # Streaming methods provided by StreamingMixin:
    # - process_input_streaming

    # Backup methods provided by BackupMixin:
    # - _command_backup
    # - _command_promote_backup
    # - anchor_memory_state

    # Context retrieval now delegated to self.context_builder
    # See agent/context_builder.py for ContextBuilder class

    # Tool execution handled via OpenAI-style function calling.
    # Features exposed as tools to the orchestrator LLM via A2A pattern.

    # Command handling delegated to self.command_handler (CommandHandler class)


    async def get_audit_response(self, text_to_audit: str) -> Dict[str, Any]:
        """Audit through the LLM service under this agent's live privacy rule:
        a local-only mode confines it to local routes (#3491).

        This is the genesis auditor. It runs before cognition, and every first
        turn waits on it, so it carries a turn call's inactivity bound
        (#2658); a call abandoned on the bound leaves genesis pending."""
        return await LLMCallWatchdog.bound_completion(
            self.llm_service,
            self.llm_service.get_audit_response(text_to_audit),
        )
        
    async def create_trusted_agent(self, agent_name: str) -> str:
        """
        Creates a new Kestrel agent identity and stores it in the trusted agents directory.
        This is a simplified, local version of the "Genesis Factory" concept.
        """
        from kestrel_sovereign.inception_service import (
            generate_kestrel_identity,
            save_kestrel_identity,
        )
        from kestrel_sovereign.storage import GraphNode

        # Generate a new identity
        try:
            new_agent_did_doc, new_agent_keys = generate_kestrel_identity()

            # Save the identity to the trusted directory
            identity_path = os.path.join(TRUSTED_AGENTS_DIR, f"{agent_name}.pem")
            os.makedirs(TRUSTED_AGENTS_DIR, exist_ok=True)
            save_kestrel_identity(new_agent_did_doc, new_agent_keys, Path(identity_path))

            # Create a node for the new agent in the current agent's knowledge graph
            # to represent the "knows" relationship.
            new_agent_node = GraphNode(
                node_id=new_agent_did_doc['id'],
                node_type="SovereignAgent",
                label=agent_name,
                properties={
                    "did": new_agent_did_doc['id'],
                    # Graph created_at is a UTC ISO-8601 contract (#3256).
                    "created_at": utc_now_iso(),
                    "trust_level": "trusted"
                }
            )
            await self.storage.graph_store.add_node(new_agent_node)

            return f"Created trusted agent '{agent_name}' with DID: {new_agent_did_doc['id']}"
        except (OSError, ValueError, KeyError, TypeError) as e:
            logging.error(f"Failed to create trusted agent: {e}")
            return f"Error creating trusted agent: {str(e)}"
        except Exception as e:
            logging.error(f"Failed to create trusted agent: {e}", exc_info=True)
            return f"Error creating trusted agent: {str(e)}"

    # anchor_memory_state is provided by BackupMixin

    # Model preference and solvency methods provided by ModelPreferenceMixin:
    # - list_available_models, set_model, get_current_model
    # - _load_model_preference, _persist_model_preference
    # - _get_local_model_fallback, check_solvency


    # Event/notification methods provided by EventManagerMixin:
    # - emit_event, add_event_listener, remove_event_listener
    # - _on_background_task_complete, get_pending_notifications


    # Request cancellation methods provided by RequestLifecycleMixin:
    # - register_active_request
    # - cancel_current_request
    # - is_request_cancelled
    # - wait_for_request_completion
    # - _cleanup_cancelled_request

    def resolve_effective_name(
        self, agent_node: Any = None, *, default: Optional[str] = None
    ) -> Optional[str]:
        """The name the agent currently answers to for this session.

        The live in-memory ``_agent_name`` is the session source of truth: every
        rename updates it, INCLUDING a volatile-mode rename that intentionally
        skips the durable graph/metadata writes (#2672 review P2). The stored
        ``agent`` graph node therefore lags the live name after a volatile
        rename, so prefer the live name and only fall back to the stored node,
        then ``default``.

        Centralizes effective-identity resolution so the PATCH /api/identity
        response, GET /api/identity, and the A2A agent card all report the same
        (live) name — instead of the endpoint and card disagreeing after a
        volatile rename by re-reading the stale durable node (#2672 review P2).
        """
        live = getattr(self, "_agent_name", None)
        if isinstance(live, str) and live.strip():
            return live
        if agent_node is not None:
            props = getattr(agent_node, "properties", None) or {}
            name = props.get("name")
            if isinstance(name, str) and name.strip():
                return name
        return default

    async def get_public_profile(self) -> dict[str, str]:
        """Public display fields shared by console discovery and signed cards."""
        node = (
            await self.storage.get_node(self.agent_id)
            if self.storage is not None else None
        )
        description = "Constitutional AI Agent with sovereign memory"
        if node is not None:
            description = node.properties.get("description", description)
        if not isinstance(description, str):
            raise ValueError("Agent public description must be text")
        return {
            "name": self.resolve_effective_name(node, default="Kestrel Agent"),
            "description": description,
        }

    async def get_agent_card(self) -> "AgentCard":
        """Return this host's signed native card under its live publication lease."""
        from kestrel_sovereign.a2a.native_publication import NativeA2APublication

        publication = vars(self).get("_native_a2a_publication")
        if not isinstance(publication, NativeA2APublication):
            raise RuntimeError("Native Agent Card requires configured public hosting")
        return await publication.get_card()

    async def _close_standalone_hold_context(
        self,
        *, withdrawals: list[BaseException] | None = None,
    ) -> tuple[bool, BaseException | None]:
        """Join the context's original resource closers, independently of callers."""
        context = vars(self).get("_standalone_hold_context")
        if context is None:
            return False, None
        from kestrel_sovereign._async_ownership import owned_task_join_ancestors
        from kestrel_sovereign.host_features.context import host_context_cleanup_owners
        from kestrel_sovereign.hold import close_bound_host_context

        custody = self._resource_custody()
        custody.acquire(STANDALONE_HOLD_CONTEXT)
        current, ancestors = asyncio.current_task(), owned_task_join_ancestors()
        context_owners = host_context_cleanup_owners(context)
        if any(owner is current or owner in ancestors for owner in context_owners):
            return False, None
        if any(not owner.done() and owner not in context_owners
               for owner in agent_shutdown_completion_owners(self)):
            custody.settle(STANDALONE_HOLD_CONTEXT, ReleaseOutcome.RETAINED)
            return False, None
        # Concurrent callers share the same context-owned resource inventory.
        # Join those exact closers without adopting another caller's later work.
        cancelled, failure = False, None
        try:
            await close_bound_host_context(context)
        except BaseException as error:
            if isinstance(error, asyncio.CancelledError) and not is_execution_control_error(error):
                cancelled = True
                if withdrawals is not None:
                    withdrawals.append(error)
            else:
                failure = execution_terminal_error(error, retain_originals=True)
        if failure is None:
            self._standalone_hold_context = None
        custody.settle(
            STANDALONE_HOLD_CONTEXT,
            ReleaseOutcome.RELEASED if failure is None else ReleaseOutcome.RETAINED,
        )
        return cancelled, failure

    async def shutdown(self, *, _ephemeral_retirement=None):
        """Properly clean up all agent resources including async MCP connections.

        The whole method is a *fallible prefix* wrapped in one try/finally.
        The prefix stops every agent-owned worker and every feature; the
        ``finally`` runs the safety-critical durable tail (background-task
        cleanup, memory shutdown, owed-snapshot record, storage close).

        Cancellation contract (#2409): agent.shutdown() is wrapped in
        ``asyncio.wait_for(..., timeout=SHUTDOWN_TIMEOUT)`` by the CLI /
        server / AgentManager paths. If the outer timeout cancels us
        *anywhere* in the prefix — while stopping the heartbeat, the resume
        monitor, the salvage worker, SecurityFeature, or any other feature —
        we must NOT skip the durable tail. So the ENTIRE prefix lives inside
        the try, the durable tail always runs in the ``finally``, and
        CancelledError is re-raised only after that tail completes (never
        reporting a successful shutdown post-cancellation).

        Deadline composition is kept coherent with the production outer
        deadline: the prefix shares a single internal budget
        (``KESTREL_AGENT_SHUTDOWN_TIMEOUT_S``, defaulting to the same value
        the outer ``wait_for`` uses) minus a durable-tail reserve, and every
        step is bounded against it. Features additionally fair-divide the
        remaining budget so a single hung early feature can consume only its
        own slice and cannot starve a later feature — or the durable tail.

        Every step releases its resource through the agent's custody (#3522).
        A step that times out, raises, or is abandoned is logged and the sweep
        goes on, and its resource stays held. The serving record is removed
        only once custody holds nothing.
        """
        finite_outcomes: list[BaseException] = []
        shutdown_cancelled = False

        def remember_finite(error, *, retain_ordinary=False, withdrawal=None):
            nonlocal shutdown_cancelled
            if withdrawal is not None:
                shutdown_cancelled = True
                if all(withdrawal is not prior for prior in finite_outcomes):
                    finite_outcomes.append(withdrawal)
            if execution_observer_cancellations(error):
                shutdown_cancelled = True
            # Shared agent state owns source-only facts. This invocation still
            # owes its finite caller every actual delivered withdrawal.
            if error is not None and (
                retain_ordinary
                or is_execution_control_error(error)
                or isinstance(error, asyncio.CancelledError)
            ) and all(error is not prior for prior in finite_outcomes):
                finite_outcomes.append(error)
            self._remember_shutdown_control(error)

        loop = asyncio.get_running_loop()
        dispatcher = getattr(self, "dispatcher", None)
        inherited_durable_admission = getattr(
            dispatcher, "has_live_durable_admission_in_current_context", None
        )
        if callable(inherited_durable_admission) and inherited_durable_admission():
            # A signal handler can call agent.shutdown(), whose bounded tail
            # creates child tasks.  ContextVars copy the parent dispatch's
            # durable admission into those children, so allowing this shutdown
            # to begin would make dispatcher teardown wait for the dispatch
            # that is itself awaiting shutdown.  Refuse before any prefix or
            # storage teardown runs; an external lifecycle owner may retry
            # once the dispatch has released its admission.
            raise RuntimeError(
                "Cannot shut down an agent from a live durable signal operation"
            )
        from kestrel_sovereign.execution_custody import (
            retire_process_runtime_custody,
        )
        if dispatcher is not None:
            try:
                dispatcher.shutdown()
            except BaseException as opening:  # noqa: BLE001 - re-raise the original after mandatory resource cleanup
                # Admission may already be closed and its original completion
                # accepted. Preserve the publication failure while the normal
                # resource sweep and durable tail join that same close owner.
                remember_finite(opening, retain_ordinary=True)
        # Borrowed tenant/shared host authority must never be retired by
        # shutting down one agent. Deny local children before any await.
        self._host_services.retire()
        retire_process_runtime_custody(getattr(self, "_execution_custody", None))
        storage_close_timeout = _minimum_storage_close_timeout(self.storage)
        # A feature may lazily create a file-backed SQLAlchemy factory during
        # its shutdown.  Reserve that backend-declared *potential* close
        # window now, before the feature sweep can populate the cache.
        storage_preclose_reservation = (
            _minimum_storage_potential_preclose_timeout(self.storage)
        )
        prefix_budget, tail_reserve = _resolve_shutdown_budget(
            self._durable_tail_minimum_budget(
                storage_close_timeout, storage_preclose_reservation
            )
        )
        # Shared deadline for the fallible prefix. Reserve headroom so the
        # durable tail runs WITHIN the outer deadline rather than relying on
        # the outer wait_for cancellation to trigger it.
        prefix_deadline = loop.time() + prefix_budget

        def _remaining() -> float:
            return max(0.0, prefix_deadline - loop.time())

        security_feature = self.features.get("SecurityFeature")
        mcp_feature = self.mcp_agent

        # ONE ordered count/budget across EVERY fallible prefix operation
        # (#2409 review). Each op gets a fair share of the LIVE remaining
        # budget divided by the number of ops still pending (itself included),
        # so a single hung EARLY op — ephemeral purge, heartbeat, resume,
        # salvage, SecurityFeature, any feature, MCP, LLM, or TaskManager —
        # can consume only its slice and never starves a later op or the
        # durable tail. This is what makes the internal deadline composition
        # coherent with the production outer wait_for.
        # Loaded features, then those a failed teardown left unreleased that
        # are no longer, or never were, loaded (#3522).
        remaining_features = [
            (name, feature)
            for name, feature in [
                *self.features.items(),
                *self._unreleased_features_not_loaded(),
            ]
            if feature is not security_feature
            and feature is not mcp_feature
            and hasattr(feature, "shutdown")
        ]

        has_ephemeral = getattr(self, "_privacy_mode", None) == PrivacyMode.EPHEMERAL
        has_heartbeat = bool(
            getattr(self, "heartbeat_runner", None)
        )
        has_resume = bool(getattr(self, "resume_monitor", None))
        has_salvage = bool(getattr(self, "context_manager", None))
        has_security = bool(security_feature and hasattr(security_feature, "shutdown"))
        has_mcp = bool(self.mcp_agent and hasattr(self.mcp_agent, "shutdown"))
        has_llm = bool(self.llm_service and hasattr(self.llm_service, "close"))
        has_task_mgr = bool(self.task_manager and hasattr(self.task_manager, "close"))
        has_host_db = vars(self).get("_resolved_local_host_db") is not None
        native_mcp = vars(self).get("_native_mcp_publication")
        has_native_mcp = native_mcp is not None or self._resource_custody().is_held("native_mcp_server")

        pending_ops = (
            int(has_ephemeral)
            + int(has_heartbeat)
            + int(has_resume)
            + int(has_salvage)
            + int(has_security)
            + len(remaining_features)
            + int(has_mcp)
            + int(has_llm)
            + int(has_task_mgr)
            + int(has_host_db)
            + int(has_native_mcp)
        )

        def _step_budget() -> float:
            """Fair share of the live remaining budget for the next op.

            Consumes one pending-op slot each call: the returned bound is
            ``remaining / pending`` (capped by the per-feature cap), so an op
            that hangs burns only its slice and the ops after it still get a
            fair division of whatever budget is left.
            """
            nonlocal pending_ops
            remaining = _remaining()
            share = remaining / pending_ops if pending_ops > 1 else remaining
            if pending_ops > 0:
                pending_ops -= 1
            return min(KESTREL_FEATURE_SHUTDOWN_TIMEOUT_S, share)

        custody = self._resource_custody()
        if vars(self).get("_standalone_hold_context") is not None:
            # A standalone helper hands the agent its Hold context after boot.
            # Held from here, before any step can reach the serving-record
            # gate, until its close is confirmed (#3522).
            custody.acquire(STANDALONE_HOLD_CONTEXT)

        async def _release_within(
            resource: str,
            label: str,
            operation: Callable[[], Any],
            budget: float,
            request: Optional[Callable[[], None]] = None,
        ) -> Optional[ReleaseOutcome]:
            """Release one resource within its fair share of the budget.

            The step reports the resource released when ``operation``
            completes within ``budget``, or whatever :class:`ReleaseOutcome`
            it returns; custody decides whether that confirms the release
            (#3522). A timeout or an error is logged and the sweep goes on,
            leaving the resource held. Cancellation propagates.

            ``request``, when given, is the owner's synchronous stop request.
            It runs before ``operation`` is started and its deadline armed,
            so the work it queues runs before ``operation``'s first turn, and
            an ``operation`` left with nothing else to wait for finishes in
            that turn. An event loop that stalls past the deadline resumes
            with the deadline's callback overdue, and asyncio runs that
            callback ahead of work queued after the stall: without the
            request, it interrupted a stop whose loop had already ended
            (#3840).

            Returns:
                What the step reported, before custody judged it, or ``None``
                when it timed out or raised.
            """
            reported: Optional[ReleaseOutcome] = None

            async def step() -> ReleaseOutcome:
                nonlocal reported
                from kestrel_sovereign._async_ownership import (
                    OwnedTaskAdmission, await_owned_task, create_owned_task,
                )

                admission = OwnedTaskAdmission()
                admitted = False
                step_deadline = loop.time() + budget
                deadline_expired = False
                requested = False
                deadline_handle = None

                def request_interrupt(task, *, expired=False):
                    nonlocal requested, deadline_expired
                    if task.done():
                        return
                    deadline_expired = deadline_expired or expired
                    if not task.cancelling():
                        requested = True
                        task.cancel()

                def expire_step(task):
                    request_interrupt(task, expired=True)

                try:
                    if request is not None:
                        request()
                    task = create_owned_task(
                        operation(), retain_originals=True, admission=admission,
                    )
                    admitted = True
                    # Queue the accepted Task BEFORE its deadline callback.
                    # Even an expired slice permits that original first turn;
                    # wait_for(coroutine, 0) never enters the body at all. Keep
                    # the pre-admission absolute deadline, not a renewed slice.
                    deadline_handle = loop.call_at(
                        step_deadline, expire_step, task,
                    )
                    # Do not await the child directly through wait_for: every
                    # repeated caller cancellation would interrupt its native
                    # unwind again. The original deadline and first withdrawal
                    # share ONE cancellation request; the join remains owned.
                    outcome = await await_owned_task(
                        task, cancel_on_caller_cancellation=request_interrupt,
                    )
                    child_error = outcome.error
                    if (requested and isinstance(child_error, asyncio.CancelledError)
                        and not is_execution_control_error(child_error)):
                        child_error = None
                    # Capture the exact delivered caller withdrawal before
                    # ordinary terminal selection can turn it into a cause.
                    remember_finite(
                        child_error,
                        retain_ordinary=outcome.cancellation is not None,
                        withdrawal=outcome.cancellation,
                    )
                    terminal = execution_terminal_error(
                        child_error, outcome.cancellation,
                        retain_originals=True, isolate_control_originals=True,
                    )
                    if terminal is not None:
                        raise terminal
                    if deadline_expired:
                        raise TimeoutError()
                    result = outcome.result
                except BaseException as opening:
                    task = admission.task
                    if task is None:
                        raise
                    # Publication-failed start gates already own their exact
                    # failure. Only an admitted operation may receive our
                    # cancellation, and never a second native unwind interrupt.
                    if admitted:
                        request_interrupt(task)
                    outcome = await await_owned_task(task)
                    child_error = outcome.error
                    if (requested
                        and isinstance(child_error, asyncio.CancelledError)
                        and not is_execution_control_error(child_error)):
                        # This is the deadline's own cooperative interrupt,
                        # not another independent native control receipt.
                        child_error = None
                    # Capture the exact delivered caller withdrawal before
                    # ordinary terminal selection can turn it into a cause.
                    remember_finite(
                        child_error,
                        retain_ordinary=outcome.cancellation is not None,
                        withdrawal=outcome.cancellation,
                    )
                    terminal = execution_terminal_error(
                        opening, child_error, outcome.cancellation,
                        retain_originals=True, isolate_control_originals=True,
                    )
                    raise terminal
                finally:
                    if deadline_handle is not None:
                        deadline_handle.cancel()
                reported = reported_outcome(result)
                return reported

            try:
                await custody.release(resource, step)
            except asyncio.CancelledError as cancellation:
                if is_execution_control_error(cancellation):
                    remember_finite(cancellation)
                    return reported
                # Whole-agent shutdown is being cancelled. Stop the sweep and
                # propagate to the durable tail via ``finally``.
                logging.warning(
                    "%s shutdown cancelled; running durable cleanup before "
                    "propagating",
                    label,
                )
                raise
            except BaseExceptionGroup as failure:
                if is_execution_control_error(failure):
                    remember_finite(failure)
                elif isinstance(failure, Exception):
                    logging.warning("Error during %s shutdown: %s", label, failure, exc_info=True)
                else:
                    raise
            except asyncio.TimeoutError as timeout:
                remember_finite(timeout)
                logging.warning(
                    "%s shutdown exceeded %.2fs; abandoning and continuing sweep",
                    label,
                    budget,
                )
            except Exception as e:
                remember_finite(e)
                logging.warning(
                    "Error during %s shutdown: %s", label, e, exc_info=True
                )
            return reported

        async def _release_feature(
            resource: str,
            label: str,
            feature,
            operation: Callable[[], Any],
            budget: float,
        ) -> None:
            """Release one feature; a shutdown that succeeded unregisters it.

            Only then does it leave the unreleased-feature registry, so one
            that failed is retried by a later shutdown (#3522).
            """
            self._keep_unreleased_feature(_feature_key(feature), feature)
            reported = await _release_within(resource, label, operation, budget)
            if reported is ReleaseOutcome.RELEASED:
                self._forget_unreleased_feature(feature)

        def _feature_shutdown(feature) -> Any:
            # Some lifecycle owners (notably isolated SDK facades) must keep
            # an exact stop coroutine alive after this fair-share deadline:
            # it may own the only subprocess handle.  The optional wrapper
            # gives such a feature the canonical agent-deadline signal, so it
            # can retain that task and return cancellation promptly instead of
            # consuming later features' and the durable tail's time. Look on
            # the class, not the instance: test doubles and dynamic adapters
            # can fabricate arbitrary attributes, which must not be mistaken
            # for this lifecycle contract.
            bounded_shutdown = getattr(
                type(feature), "shutdown_with_agent_deadline", None
            )
            prepare_bounded_shutdown = getattr(
                type(feature), "prepare_shutdown_with_agent_deadline", None
            )
            if callable(prepare_bounded_shutdown):
                # A zero fair share is still a terminal shutdown request.
                # Establish isolated runtime ownership before wait_for can
                # cancel its coroutine prior to the first instruction in its
                # async body.
                feature.prepare_shutdown_with_agent_deadline()
            if callable(bounded_shutdown):
                return feature.shutdown_with_agent_deadline()
            return feature.shutdown()

        def _feature_key(feature) -> str | None:
            return next(
                (key for key, value in self.features.items() if value is feature),
                getattr(feature, "name", None),
            )

        def _feature_resource(feature) -> str:
            return feature_resource_name(_feature_key(feature))

        def _stop_request(worker) -> Optional[Callable[[], None]]:
            # A worker's synchronous stop request, made before its step's
            # deadline is armed (#3840). Looked up on the class, for the same
            # reason as shutdown_with_agent_deadline above.
            request = getattr(type(worker), "request_stop", None)
            return worker.request_stop if callable(request) else None

        try:
            if has_native_mcp:
                await _release_within("native_mcp_server", "Native MCP server",
                    self._close_native_mcp_publication, _step_budget(),
                    request=self._withdraw_native_mcp_publication)

            # EPHEMERAL hard-purge defense-in-depth (#767 / #2673). If the agent
            # process is exiting while still in EPHEMERAL, the session is
            # closing — fire the hard-purge so any leak doesn't survive the
            # restart. Shutdown stays bounded, but a failed or timed-out purge is
            # reported at ERROR severity with durable audit evidence rather than
            # swallowed as a best-effort success.
            try:
                if isinstance(_ephemeral_retirement, BaseException):
                    raise _ephemeral_retirement
                if _ephemeral_retirement is not None or getattr(self, "_privacy_mode", None) == PrivacyMode.EPHEMERAL:
                    await self._purge_ephemeral_on_shutdown(
                        timeout=_step_budget(), retirement=_ephemeral_retirement,
                    )
            except BaseException as purge_failure:
                # Keep the original result for the caller after releasing the
                # remaining worker, feature and transport owners.
                remember_finite(purge_failure, retain_ordinary=True)

            if hasattr(self, 'heartbeat_runner') and self.heartbeat_runner:
                await _release_within(
                    "heartbeat_runner",
                    "Heartbeat",
                    self.heartbeat_runner.stop,
                    _step_budget(),
                    request=_stop_request(self.heartbeat_runner),
                )

            # Stop resume monitor (#1545)
            if hasattr(self, 'resume_monitor') and self.resume_monitor:
                await _release_within(
                    "resume_monitor",
                    "Resume monitor",
                    self.resume_monitor.stop,
                    _step_budget(),
                    request=_stop_request(self.resume_monitor),
                )

            # Stop C / #1311 durable salvage worker. Drains in-flight
            # summary tasks; the janitor catches up the rest on next start.
            if hasattr(self, "context_manager") and self.context_manager:
                await _release_within(
                    "salvage_worker",
                    "Salvage worker",
                    self.context_manager.stop_salvage_worker,
                    _step_budget(),
                )

            # Shutdown security feature if it exists
            if security_feature and hasattr(security_feature, 'shutdown'):
                await _release_feature(
                    _feature_resource(security_feature),
                    "Security feature",
                    security_feature,
                    security_feature.shutdown,
                    _step_budget(),
                )

            # Shutdown every other loaded feature, and every feature an
            # earlier failed teardown left unreleased (#3522), via its
            # standard lifecycle (#2409). Feature-owned background workers
            # (health, delivery, scheduler, ...) only cancel/await when their
            # own shutdown() runs; whole-agent shutdown previously reached only
            # SecurityFeature, leaking those workers past process exit.
            # Skip SecurityFeature (already stopped above) and the MCP agent
            # (handled by its own block below) so neither is double-stopped,
            # and run here — before storage teardown — so a feature can still
            # flush against live storage without racing it. ``remaining_features``
            # was computed above and folded into the shared ``pending_ops``
            # count, so each feature already fair-divides the SAME live budget
            # as every other prefix op (heartbeat, MCP, LLM, TaskManager, ...).
            for feature_name, feature in remaining_features:
                await _release_feature(
                    feature_resource_name(feature_name),
                    f"Feature '{feature_name}'",
                    feature,
                    lambda feature=feature: _feature_shutdown(feature),
                    _step_budget(),
                )

            # Shutdown MCP agent if it exists
            if self.mcp_agent and hasattr(self.mcp_agent, 'shutdown'):
                await _release_feature(
                    _feature_resource(self.mcp_agent),
                    "MCP",
                    self.mcp_agent,
                    self.mcp_agent.shutdown,
                    _step_budget(),
                )

            # Close LLM service async clients
            if self.llm_service and hasattr(self.llm_service, 'close'):
                await _release_within(
                    "llm_service",
                    "LLM service",
                    self.llm_service.close,
                    _step_budget(),
                )

            if has_host_db:
                host_db_budget = _step_budget()
                if not self._has_pending_llm_storage_dependents():
                    await _release_within(
                        "host_key_database", "Host key database",
                        self._close_local_host_db, host_db_budget,
                    )

            # Close TaskManager stores (critical for preventing thread leaks)
            if self.task_manager and hasattr(self.task_manager, 'close'):
                await _release_within(
                    "task_manager",
                    "TaskManager",
                    partial(self._close_native_task_manager, self.task_manager),
                    _step_budget(),
                )
        except asyncio.CancelledError as cancellation:
            remember_finite(cancellation)
            shutdown_cancelled = True
        finally:
            # Re-read the actual cache at the tail boundary.  The original
            # potential reservation remains the floor, so a factory created
            # by feature shutdown cannot spend the primary backend's worker
            # close window.  This stays inside ``tail_reserve`` — and thus the
            # production outer shutdown bound — because that reservation was
            # composed before the prefix started.
            storage_preclose_timeout = max(
                storage_preclose_reservation,
                _minimum_storage_preclose_timeout(self.storage),
            )
            # Durable cleanup tail — safety-critical, always runs even under
            # cancellation. It has its OWN finite, honest deadline
            # (``tail_reserve``) so a tail step that hangs or suppresses
            # cancellation cannot make the outer wait_for / CLI "forcing exit"
            # branch unreachable. Returns whether cancellation was observed
            # and whether any step degraded (abandoned/errored).
            try:
                tail_cancelled, tail_degraded = await self._run_durable_shutdown_tail(
                    tail_reserve,
                    storage_close_timeout=storage_close_timeout,
                    storage_preclose_timeout=storage_preclose_timeout,
                )
            except BaseException as tail_failure:
                remember_finite(tail_failure, retain_ordinary=True)
                # This phase can report cancellation inside an original group.
                # Preserve the entire error unchanged; this flag only defers
                # its remaining owners to completion. A withdrawal handled
                # before this call is not a new outcome of this tail.
                tail_cancelled = any(
                    isinstance(error, asyncio.CancelledError)
                    for error in _explicit_control_chain(tail_failure)
                )
                tail_degraded = True
            if tail_cancelled:
                shutdown_cancelled = True

        # A timed dispatcher guard transfers ownership of the remaining
        # dispatcher-drain -> storage-close sequence to one agent-owned task.
        # On an ordinary shutdown we join it here, so this method never reports
        # completion while the shared SQLite worker remains open.  If an outer
        # lifecycle timeout already cancelled us, leave the continuation
        # shielded and let that lifecycle owner join it before removing the
        # agent; re-raising below preserves the cancellation contract.
        dispatcher_owner_fenced = bool(
            getattr(dispatcher, "durable_shutdown_owner_fenced", False)
        )
        llm_owner_fenced = self._has_pending_llm_storage_dependents()
        mcp_owner_fenced = custody.is_held("native_mcp_server")
        if not shutdown_cancelled and not dispatcher_owner_fenced and not llm_owner_fenced and not mcp_owner_fenced:
            try:
                await self.wait_for_shutdown_completion(defer_cancellation=False)
            except asyncio.CancelledError as cancellation:
                remember_finite(cancellation)
                shutdown_cancelled = True
            except (Exception, BaseExceptionGroup) as failure:
                remember_finite(failure, retain_ordinary=True)
                tail_degraded = True
        elif dispatcher_owner_fenced or llm_owner_fenced or mcp_owner_fenced:
            # The continuation owns storage close after the hostile cognition
            # task settles. Returning degraded keeps shutdown bounded without
            # making that live task peer-reclaimable in this process.
            tail_degraded = True
        elif (
            self._durable_shutdown_continuation is not None
            and not self._durable_shutdown_continuation.done()
        ):
            # We must propagate the caller's timeout, but must not describe
            # shutdown as complete while its owned dispatcher-to-storage tail
            # is still running.
            tail_degraded = True

        context_withdrawals: list[BaseException] = []
        context_cancelled, context_failure = await self._close_standalone_hold_context(
            withdrawals=context_withdrawals,
        )
        finite_outcomes.extend(context_withdrawals)
        shutdown_cancelled = shutdown_cancelled or context_cancelled
        if context_failure is not None:
            remember_finite(context_failure)
            tail_degraded = True
            logging.warning(
                "Standalone Hold context shutdown failed: %s",
                context_failure,
                exc_info=(
                    type(context_failure),
                    context_failure,
                    context_failure.__traceback__,
                ),
            )

        # A degraded durable cleanup is recorded as this agent's shutdown
        # result: a later shutdown reports it too, not completion, even when
        # its own pass found nothing left to degrade (#4000).
        if tail_degraded:
            self._durable_cleanup_degraded = True
        elif vars(self).get("_durable_cleanup_degraded", False):
            tail_degraded = True
            logging.warning(
                "An earlier shutdown of this agent left its durable cleanup "
                "DEGRADED; this shutdown reports that recorded result."
            )

        # Physical retirement still runs for every owner. Its completion does
        # not turn an unresolved COMMIT/authority receipt into successful Stop.
        finite_terminal = execution_terminal_error(
            vars(self).get("_shutdown_control"), *finite_outcomes,
            retain_originals=True, isolate_control_originals=True,
        )
        if finite_terminal is not None:
            raise finite_terminal
        if shutdown_cancelled:
            # Never report success after cancellation: re-raise so the outer
            # asyncio.wait_for surfaces the timeout/cancellation. Report the
            # tail honestly — only say cleanup "completed" when it actually
            # did; if a step was abandoned, say so.
            if tail_degraded:
                logging.warning(
                    "Kestrel Agent shutdown cancelled; durable cleanup ran but "
                    "was DEGRADED (one or more steps abandoned — see warnings "
                    "above); propagating cancellation."
                )
            else:
                logging.warning(
                    "Kestrel Agent shutdown cancelled; durable cleanup "
                    "completed; propagating cancellation."
                )
            raise asyncio.CancelledError()

        # The serving record stays while custody holds anything (#3522); it
        # goes stale once this process exits.
        self._release_serving_record()
        if tail_degraded:
            logging.warning(
                "Kestrel Agent async shutdown complete, but durable cleanup "
                "was DEGRADED — one or more steps were abandoned "
                "(see warnings above)."
            )
        else:
            logging.info("Kestrel Agent async shutdown complete.")

    def _durable_tail_minimum_budget(
        self,
        storage_close_timeout: float,
        storage_preclose_timeout: float = 0.0,
    ) -> float:
        """Return the durable-tail floor needed for a storage close contract.

        SQLite's close must retain enough time for its aiosqlite worker to
        exit.  The preceding durable operations retain their existing minimum
        attempts, and this reservation makes their aggregate guards plus the
        SQLite requirement fit inside the same bounded tail deadline.
        """
        if storage_close_timeout <= 0.0:
            return 0.0

        memory_system = getattr(self, "memory_system", None)
        run_memory = bool(memory_system and hasattr(memory_system, "shutdown"))
        sync_service = getattr(self, "_sync_service", None)
        run_sync = bool(sync_service and sync_service.is_running)
        dispatcher = getattr(self, "dispatcher", None)
        run_dispatcher = bool(
            dispatcher and hasattr(dispatcher, "shutdown_durable_delivery")
        )
        run_storage = hasattr(self.storage, "close")
        if not run_storage:
            return 0.0

        # The cached SQLAlchemy factory is a separate, bounded pre-close
        # operation.  Its own SQLite driver workers need their own declared
        # reservation; it must not consume the primary close's reservation.
        run_storage_preclose = _storage_preclose(self.storage) is not None
        # The dispatcher releases runtime-owner liveness and any raw volatile
        # handoffs before storage closes. It is a distinct guarded tail step,
        # so its minimum must be reserved alongside background cleanup,
        # memory, and the two sync phases.
        preceding_steps = (
            1 + int(run_dispatcher) + int(run_memory) + 2 * int(run_sync)
        )
        preclose_minimum = (
            max(KESTREL_SHUTDOWN_TAIL_MIN_STEP_S, storage_preclose_timeout)
            if run_storage_preclose
            else 0.0
        )
        return (
            preceding_steps * KESTREL_SHUTDOWN_TAIL_MIN_STEP_S
            + preclose_minimum
            + storage_close_timeout
        )

    async def _run_durable_shutdown_tail(
        self,
        tail_reserve: float,
        *,
        storage_close_timeout: float | None = None,
        storage_preclose_timeout: float | None = None,
    ) -> tuple[bool, bool]:
        """Run the safety-critical durable shutdown steps.

        These persist data and prevent leaks (agent-owned background-task
        cleanup, memory shutdown, the owed-snapshot record, and storage
        close) and MUST complete even when a feature/MCP/LLM/TaskManager
        shutdown above was cancelled by the outer ``asyncio.wait_for``
        timeout. Each step guards its own errors so one failure never skips
        the rest.

        The tail is itself BOUNDED (#2409 review). Python ``asyncio.wait_for``
        cancels once and then waits for cancellation to complete; if the tail
        performed fresh *unbounded* awaits, a step that hangs or suppresses
        cancellation would make the outer timeout / "forcing exit" branch
        unreachable forever. So every step runs against a finite guard derived
        from ``tail_reserve`` and is ABANDONED (not awaited) if it exceeds the
        guard. Each data-critical step still gets a nonzero attempt
        (``KESTREL_SHUTDOWN_TAIL_MIN_STEP_S``).

        Returns ``(cancelled, degraded)``:
        * ``cancelled`` — a step observed cancellation, so the caller
          re-raises ``CancelledError`` after the tail (never reporting a
          successful shutdown post-cancellation).
        * ``degraded`` — a step was abandoned past its guard or errored, so
          the caller must NOT describe the cleanup as "completed".
        """
        loop = asyncio.get_running_loop()

        state = {"cancelled": False, "degraded": False}
        admission_failures: list[BaseException] = []
        # This tail's caller withdrawing (its deadline or cancellation): owed
        # to that caller alone, never kept in the agent's shutdown control.
        caller_withdrawals: list[BaseException] = []

        def tail_result(degraded=None):
            # Independent tail steps get their attempt before an admission
            # fault is surfaced. Early ownership-transfer returns still report
            # that same failure, never silently convert it into degraded success.
            # A caller that withdrew meanwhile is reported in the same error,
            # so its shutdown stays bounded by that withdrawal (#4000).
            if admission_failures:
                raise execution_terminal_error(
                    vars(self).get("_shutdown_control"), *admission_failures,
                    *caller_withdrawals,
                    retain_originals=True, isolate_control_originals=True,
                )
            return state["cancelled"], state["degraded"] if degraded is None else degraded

        # Count the tail steps that will actually run so each fair-divides the
        # live remaining tail budget (with a nonzero floor per step).
        memory_system = getattr(self, "memory_system", None)
        run_memory = bool(memory_system and hasattr(memory_system, "shutdown"))
        sync_service = getattr(self, "_sync_service", None)
        run_sync = bool(sync_service and sync_service.is_running)
        dispatcher = getattr(self, "dispatcher", None)
        run_dispatcher = bool(
            dispatcher and hasattr(dispatcher, "shutdown_durable_delivery")
        )
        run_storage = hasattr(self.storage, "close")
        if storage_close_timeout is None:
            storage_close_timeout = _minimum_storage_close_timeout(self.storage)
        # Native storage owns physical backend retirement even when its close
        # reservation is zero (PostgreSQL). A cancelled observer must retain
        # that original owner, never close the coroutine joining its backend.
        native_storage_resource = (
            self.storage
            if getattr(self.storage, "native_retirement_owner", None) is self.storage
            else None
        )
        if storage_preclose_timeout is None:
            storage_preclose_timeout = max(
                _minimum_storage_potential_preclose_timeout(self.storage),
                _minimum_storage_preclose_timeout(self.storage),
            )
        if not run_storage:
            storage_close_timeout = 0.0
            storage_preclose_timeout = 0.0

        tail_minimum = self._durable_tail_minimum_budget(
            storage_close_timeout, storage_preclose_timeout
        )
        # The normal (non-SQLite) path retains its existing fair-share
        # allocation.  SQLite adds a declared reservation, which includes the
        # preceding tail-step floors, so a short fair share cannot cancel the
        # worker-exit wait before its own deadline.
        # ``tail_reserve`` was already resolved and clamped against the
        # production outer deadline.  It is the one authoritative tail
        # deadline: never recompute a larger deadline here from a backend
        # requirement, because that would silently discard the outer-budget
        # clamp when a configuration cannot fit.
        tail_deadline = loop.time() + max(0.0, tail_reserve)
        # The sync path makes TWO guarded steps (owed record + stop), so it must
        # count as two in the fair-division denominator — otherwise sync-stop
        # runs at pending_steps==1 and claims the entire remaining budget,
        # starving the data-critical storage-close of its fair share.
        storage_preclose = _storage_preclose(self.storage)
        run_storage_preclose = storage_preclose is not None
        pending_steps = (
            1
            + int(run_dispatcher)
            + int(run_memory)
            + 2 * int(run_sync)
            + int(run_storage_preclose)
            + int(run_storage)
        )
        reserved_minimum = tail_minimum

        def _step_guard(minimum: float = KESTREL_SHUTDOWN_TAIL_MIN_STEP_S) -> float:
            nonlocal pending_steps, reserved_minimum
            remaining = max(0.0, tail_deadline - loop.time())
            if storage_close_timeout > 0.0:
                # Preserve every later step's minimum.  Giving an earlier tail
                # operation an ordinary fair share could otherwise consume the
                # SQLite close reservation before storage is reached.
                excess = max(0.0, remaining - reserved_minimum)
                share = excess / pending_steps if pending_steps > 0 else 0.0
                # A required close reservation can exceed the total shutdown
                # budget.  In that incoherent configuration the resolver
                # gives the durable tail all available time; this live clamp
                # keeps every individual guard inside that same deadline
                # rather than creating a second, larger one here.
                guard = min(remaining, max(0.0, minimum) + share)
                reserved_minimum = max(0.0, reserved_minimum - minimum)
                if pending_steps > 0:
                    pending_steps -= 1
                return guard
            share = remaining / pending_steps if pending_steps > 1 else remaining
            if pending_steps > 0:
                pending_steps -= 1
            return max(KESTREL_SHUTDOWN_TAIL_MIN_STEP_S, share)

        def _harvest(
            task,
            label: str,
            *,
            defer_failure_report: bool = False,
        ) -> str:
            """Read a completed task's outcome, recording degradation."""
            from kestrel_sovereign._async_ownership import owned_task_error

            exc = owned_task_error(task)
            self._remember_shutdown_control(
                exc, retain_originals=True, retain_cancellation=True,
            )
            if isinstance(exc, asyncio.CancelledError):
                state["cancelled"] = True
                return "cancelled"
            if exc is None:
                return "ok"
            if not defer_failure_report:
                logging.warning(
                    "Durable shutdown step '%s' failed: %s",
                    label,
                    exc,
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
                state["degraded"] = True
            return "error"

        def _abandon(task, *, retirement_resource=None) -> None:
            """Stop observing a tail step without dropping its native owners.

            Native retirement keeps its exact original Task and eventual
            evidence. It is never coroutine-closed while joining an accepted
            physical closer. The legacy hard-stop fallback below applies only
            to steps without that explicit native-retirement contract.

            Legacy steps that suppress cancellation get their existing Python
            coroutine-close attempt. That is not a native retirement ACK and
            cannot stand in for joining an accepted physical closer. A done
            callback harvests the legacy task's eventual exception too.
            """
            if retirement_resource is not None:
                from kestrel_sovereign._async_ownership import (
                    owned_task_error,
                )
                # The observer spent its budget; the admitted native operation
                # still owns its work and eventual physical retirement. Do not
                # cancel it or turn this observer timeout into permanent native
                # failure evidence. The lifecycle/reaper joins the same task.
                self._durable_shutdown_tail_tasks.add(task)

                def retain_native_terminal(completed):
                    self._remember_shutdown_control(
                        owned_task_error(completed), retain_originals=True,
                        retain_cancellation=True,
                    )

                try:
                    task.add_done_callback(retain_native_terminal)
                except BaseException as publication:
                    # Keep the accepted owner even if publishing its observer
                    # fails; report that finite fault after independent cleanup.
                    self._remember_shutdown_control(publication, retain_cancellation=True)
                    admission_failures.append(publication)
                return  # NEVER close the coroutine joining its native closer.
            task.cancel()  # cooperative first for legacy, non-native steps
            coro = task.get_coro()
            if coro is not None:
                try:
                    coro.close()  # legacy Python-frame unwind, not a native ACK
                except Exception as failure:
                    self._remember_shutdown_control(failure)
            # Retrieve the eventual exception once the task reconciles to done.
            def retain_terminal(completed):
                try:
                    failure = completed.exception()
                except asyncio.CancelledError as cancellation:
                    failure = cancellation
                self._remember_shutdown_control(failure)
            task.add_done_callback(retain_terminal)

        def _caller_withdrew(withdrawal: asyncio.CancelledError) -> None:
            """Note this tail's caller withdrawing, without keeping it (#4000).

            The withdrawal is that caller's own deadline or cancellation, and
            it reaches that caller only: through ``state["cancelled"]``, or in
            the error ``tail_result`` raises. Kept in the agent's shutdown
            control, every later shutdown raised it again, though no deadline
            of its own had passed. Control evidence the withdrawal carries is
            kept as before.
            """
            state["cancelled"] = True
            if all(withdrawal is not prior for prior in caller_withdrawals):
                caller_withdrawals.append(withdrawal)
            self._remember_shutdown_control(withdrawal, retain_originals=True)

        async def _bounded(
            coro,
            guard: float,
            label: str,
            *,
            shielded: bool = False,
            defer_failure_report: bool = False,
            retirement_resource=None,
        ):
            """Run one tail step bounded by ``guard``.

            The coroutine is scheduled as a task and awaited only up to
            ``guard`` via ``asyncio.wait`` — which, unlike ``asyncio.wait_for``,
            does NOT wait for the task's cancellation to complete on timeout.
            At the guard, the tail stops waiting and records degradation; it
            does not renew the observer budget. Legacy steps keep their old
            cancellation/frame-unwind fallback. Native-retirement steps retain
            their original Task and eventual physical-close evidence instead.
            When ``shielded`` the underlying task keeps running if the
            tail's own await is cancelled externally (used for
            the owed-snapshot record so cancellation neither aborts it nor skips the
            following ``stop()``); it is still bounded by ``guard``. An explicit
            retirement resource retains the Task past that observation bound;
            completion remains owned and a later completion waiter joins it.
            """
            # Every guard and any cancellation grace shares the one live tail
            # deadline.  In particular, an externally-cancelled shielded
            # close must not receive a fresh full guard after the deadline.
            guard = min(max(0.0, guard), max(0.0, tail_deadline - loop.time()))
            if retirement_resource is None:
                task = asyncio.ensure_future(coro)
            else:
                from kestrel_sovereign._async_ownership import (
                    OwnedTaskAdmission, await_owned_task, create_owned_task, owned_task_admission_error,
                )

                admission = OwnedTaskAdmission()
                try:
                    from kestrel_sovereign.execution_custody import bind_execution_cleanup
                    with bind_execution_cleanup(retirement_resource):
                        task = create_owned_task(
                            coro, retirement_resource=retirement_resource,
                            retain_originals=True, admission=admission,
                        )
                except BaseException as failure:
                    accepted = admission.task
                    outcome = await await_owned_task(accepted) if accepted is not None else None
                    terminal = execution_terminal_error(
                        owned_task_admission_error(retirement_resource, admission, failure),
                        outcome.error if outcome is not None else None,
                        outcome.cancellation if outcome is not None else None,
                        retain_originals=True, isolate_control_originals=True,
                    )
                    if outcome is not None and outcome.cancellation is not None:
                        state["cancelled"] = True
                    self._remember_shutdown_control(terminal)
                    admission_failures.append(terminal)
                    state["degraded"] = True
                    return "error"
            try:
                done, _pending = await asyncio.wait({task}, timeout=guard)
            except asyncio.CancelledError as withdrawal:
                # The tail's own await was cancelled externally. ``asyncio.wait``
                # does not cancel its futures, so a shielded task is still
                # running — give it a bounded chance to finish so data-critical
                # steps are not aborted, then propagate via state["cancelled"].
                _caller_withdrew(withdrawal)
                if shielded:
                    cancellation_grace = min(
                        guard, max(0.0, tail_deadline - loop.time())
                    )
                    try:
                        done, _pending = await asyncio.wait(
                            {task}, timeout=cancellation_grace
                        )
                    except asyncio.CancelledError as withdrawal:
                        _caller_withdrew(withdrawal)
                        _abandon(task, retirement_resource=retirement_resource)
                        if not defer_failure_report:
                            state["degraded"] = True
                        return "abandoned"
                    if task in done:
                        return _harvest(
                            task,
                            label,
                            defer_failure_report=defer_failure_report,
                        )
                    _abandon(task, retirement_resource=retirement_resource)
                    if not defer_failure_report:
                        state["degraded"] = True
                    return "abandoned"
                _abandon(task, retirement_resource=retirement_resource)
                return "cancelled"

            if task not in done:
                # This observation spent its guard. Retain accepted native
                # work for the lifecycle join; legacy steps keep their bounded
                # unwind rather than extending this observer indefinitely.
                _abandon(task, retirement_resource=retirement_resource)
                if not defer_failure_report:
                    logging.warning(
                        "Durable shutdown step '%s' exceeded %.2fs; abandoned "
                        "(shutdown degraded).",
                        label,
                        guard,
                    )
                    state["degraded"] = True
                return "abandoned"

            return _harvest(
                task,
                label,
                defer_failure_report=defer_failure_report,
            )

        # Each step below releases its resource through the agent's custody
        # (#3522): an abandoned, failed, or cancelled step leaves it held.
        custody = self._resource_custody()

        def _released(operation: Callable[[], Any]) -> Callable[[], Any]:
            async def step() -> ReleaseOutcome:
                return reported_outcome(await operation())

            return step

        # Cancel agent-owned background work before storage/sync shutdown.
        await _bounded(
            custody.release(
                "background_tasks", _released(self._shutdown_background_tasks)
            ),
            _step_guard(),
            "background-tasks",
        )

        # Durable signal events retain only their policy-safe projection, but
        # the dispatcher can briefly hold a same-process live payload handoff
        # for a worker that claims before restart.  It is never durable and
        # must not outlive this agent instance.
        dispatcher_shutdown_complete = True
        if run_dispatcher:

            async def release_dispatcher() -> ReleaseOutcome:
                delivered = _dispatcher_release_outcome(
                    await dispatcher.shutdown_durable_delivery()
                )
                if getattr(dispatcher, "durable_shutdown_owner_fenced", False):
                    # Cognition still holds its delivery; the continuation
                    # below releases the dispatcher once it settles.
                    return ReleaseOutcome.RETAINED
                return delivered

            dispatcher_shutdown_status = await _bounded(
                custody.release("signal_dispatcher", release_dispatcher),
                _step_guard(),
                "durable-signal-dispatcher",
            )
            dispatcher_shutdown_complete = dispatcher_shutdown_status == "ok"
            if getattr(dispatcher, "durable_shutdown_owner_fenced", False):
                await self._ensure_durable_shutdown_continuation(dispatcher)
                logging.warning(
                    "Durable cognition is still running after shutdown cancellation; "
                    "keeping owner liveness and storage fenced until it settles."
                )
                # Other bounded shutdown work remains safe and useful (memory
                # bookkeeping and sync workers do not own the retained
                # delivery lease). The continuation observed below is the
                # sole fence around shared storage close.
                state["degraded"] = True
                dispatcher_shutdown_complete = False
            # The dispatcher owns an independent, shielded teardown task, so
            # caller cancellation cannot strand committed work.  If its task
            # outlives this guard, it may still be using the same backend;
            # closing storage here would recreate the post-close audit-write
            # race. The agent-owned continuation below joins it first.

        # Stop memory-owned bookkeeping before storage/sync shutdown.
        if run_memory:
            await _bounded(
                custody.release("memory_system", _released(memory_system.shutdown)),
                _step_guard(),
                "memory-system",
            )

        # Shutdown uploads no snapshot (#4028). An agent database is gigabytes
        # and its upload takes many minutes, far past any stop the host can
        # wait for, so a final upload was always cut off by SIGKILL. Record
        # the remote snapshot as owed instead: the next scheduled backup sends
        # it. Storage close below keeps the local work. The record is SHIELDED
        # so cancellation neither aborts it nor skips the ``stop()``.
        if run_sync:
            status = await _bounded(
                sync_service.record_remote_snapshot_owed(),
                _step_guard(),
                "sync-snapshot-owed",
                shielded=True,
                retirement_resource=sync_service,
            )
            # Always attempt stop() — even if the record was abandoned or
            # cancellation was observed — so the sync worker is released.
            # stop() waits for a pass some other task started, which is
            # remote work the host's shutdown budget bounds
            # (``cancel_retained_remote_work``).

            async def release_sync() -> ReleaseOutcome:
                stopped = reported_outcome(await sync_service.stop())
                if status in {"abandoned", "cancelled"}:
                    # The unfinished record may still be writing the sync
                    # state file (#3522).
                    return ReleaseOutcome.RETAINED
                return stopped

            # SHIELDED, as the final snapshot it replaced was: a pass it
            # waits for keeps its grace when the tail itself is cancelled.
            await _bounded(
                custody.release("sync_service", release_sync),
                _step_guard(),
                "sync-stop",
                shielded=True,
                retirement_resource=sync_service,
            )

        # Another lifecycle caller may already have spent the dispatcher guard
        # and installed the unique continuation while this tail was stopping
        # memory/sync work.  That task owns the eventual close; a second tail
        # must join or retry it rather than closing the same backend directly.
        continuation = self._durable_shutdown_continuation
        if continuation is not None:
            if continuation.done() and (
                continuation.cancelled() or continuation.exception() is not None
            ):
                continuation = await self._ensure_durable_shutdown_continuation(
                    dispatcher
                )
            return tail_result()

        if run_dispatcher and not dispatcher_shutdown_complete:
            await self._ensure_durable_shutdown_continuation(dispatcher)
            logging.warning(
                "Durable signal dispatcher teardown exceeded the bounded "
                "tail guard; an agent-owned continuation will close storage "
                "after owner release."
            )
            return tail_result()

        if self._has_pending_llm_storage_dependents():
            await self._ensure_durable_shutdown_continuation(dispatcher)
            # The finite shutdown boundary hands off to an explicit lifecycle
            # join. Neither SQLAlchemy nor primary storage may close early.
            return tail_result(True)
        await self._join_llm_storage_dependents()

        if custody.is_held("native_mcp_server"):
            # The finite prefix withdrew only its observation. This explicit
            # agent-owned continuation joins the original SDK/request drain
            # and then enters the shared primary-storage retirement boundary.
            await self._ensure_durable_shutdown_continuation(dispatcher)
            return tail_result(True)

        if custody.is_held("task_manager"):
            # The finite prefix could not join the native manager. Keep its
            # primary backend and SQLAlchemy owners available for a retry.
            logging.getLogger(__name__).warning("Retaining primary storage until native task-manager release completes")
            return tail_result(True)

        # Dispose an optional cached SQLAlchemy engine as its own bounded
        # phase.  Otherwise a slow engine disposal can consume the guard that
        # the following primary SQLite close requires to drain its worker.
        storage_preclose_status = None
        preclose_reported = ReleaseOutcome.RELEASED
        if storage_preclose is not None:

            async def run_preclose() -> None:
                nonlocal preclose_reported
                preclose_reported = await self._preclose_primary_storage(storage_preclose)

            storage_preclose_status = await _bounded(
                run_preclose(),
                _step_guard(
                    max(KESTREL_SHUTDOWN_TAIL_MIN_STEP_S, storage_preclose_timeout)
                ),
                "storage-sqla-pre-close",
                shielded=(storage_preclose_timeout > 0.0 or
                          native_storage_resource is not None),
                retirement_resource=native_storage_resource,
                # The primary SQLite backend owns an independent worker.  It
                # must receive its reserved close chance before a pre-close
                # timeout/error is reported as degraded.
                defer_failure_report=True,
            )

        # Close storage — SQLite gets its declared worker-exit reservation and
        # keeps running through an external cancellation until that bounded
        # contract completes. Native backends also retain their physical close
        # owner through observer withdrawal; legacy custom stores are unchanged.
        if run_storage:
            storage = self.storage

            async def close_storage() -> ReleaseOutcome:
                closed = await self._close_primary_storage(storage)
                if storage_preclose_status in {"error", "abandoned", "cancelled"}:
                    # The cached SQLAlchemy engine may still hold the store.
                    return ReleaseOutcome.RETAINED
                if preclose_reported is not ReleaseOutcome.RELEASED:
                    return preclose_reported
                return closed

            await _bounded(
                custody.release("storage", close_storage),
                _step_guard(storage_close_timeout),
                "storage-close",
                shielded=(storage_close_timeout > 0.0 or
                          native_storage_resource is not None),
                retirement_resource=native_storage_resource,
            )

        if storage_preclose_status in {"error", "abandoned"}:
            logging.warning(
                "Durable shutdown step 'storage-sqla-pre-close' %s; primary "
                "storage close was attempted before reporting shutdown "
                "degraded.",
                storage_preclose_status,
            )
            state["degraded"] = True

        return tail_result()
