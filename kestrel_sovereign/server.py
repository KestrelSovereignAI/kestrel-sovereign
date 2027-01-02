#!/usr/bin/env python3
"""
A FastAPI server to expose Kestrel agent functionality as a service.
"""
import argparse
import asyncio
import logging
import os
import re
import secrets
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, fields
from dataclasses import field as dataclass_field
from datetime import datetime
from pathlib import Path
from typing import Awaitable, Callable, Optional

from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, HTTPException, Request, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.routing import (
    APIRoute,
    APIWebSocketRoute,
    RouteContext,
    iter_route_contexts,
)
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from slowapi.errors import RateLimitExceeded
from starlette.routing import (
    Match,
)
from starlette.routing import (
    Route as StarletteRoute,
)
from starlette.routing import (
    WebSocketRoute as StarletteWebSocketRoute,
)

from kestrel_sovereign.a2a.transport_auth import (
    A2A_TRANSPORT_KEY_HEADER,
    ensure_a2a_transport_key,
    is_a2a_transport_only_process,
    is_peer_directory_request,
)
from kestrel_sovereign.api_errors import (
    api_error_response,
    api_unhandled_exception_handler,
    register_api_error_handlers,
)
from kestrel_sovereign.auth import normalize_api_key
from kestrel_sovereign.event_loop_watchdog import event_loop_stall_watchdog
from kestrel_sovereign.execution_custody import (
    execution_finite_error,
    execution_observation_error,
    is_execution_control_error,
)
from kestrel_sovereign.kestrel_agent import (
    KestrelAgent,
    agent_shutdown_completion_owners,
    await_agent_shutdown_completion,
    await_lifecycle_task_completion,
)
from kestrel_sovereign.kestrel_config.constants import SHUTDOWN_TIMEOUT
from kestrel_sovereign.lifecycle_checks import verify_identity_isolation
from kestrel_sovereign.llm.lifecycle import (
    drain_unpublished_llm_owners,
    retire_unpublished_llm,
)
from kestrel_sovereign.llm.service import LLMService
from kestrel_sovereign.main import get_agent_did_async
from kestrel_sovereign.multi_agent.agent_release import (
    AgentResourceReleases,
    not_yet_released_summary,
    release_reports,
    standalone_spawn_manager_of,
)
from kestrel_sovereign.paths import SKIP_DOTENV_ENV
from kestrel_sovereign.rate_limit import limiter
from kestrel_sovereign.router_inclusion import atomic_router_inclusion
from kestrel_sovereign.security.bootstrap_access import (
    forwarding_header_names,
    is_bootstrap_authority_allowed,
    is_bootstrap_host_allowed,
    is_bootstrap_origin_allowed,
)
from kestrel_sovereign.security.sovereign_key import mark_ephemeral_sovereign_key
from kestrel_sovereign.stop.invocation import (
    OWNER_ADMITTING_STATUSES,
    OWNER_HEALTHY,
    OWNER_IDLE_HEARTBEAT_DOWN,
    OWNER_LIFECYCLE_STATUSES,
    OWNER_SELF_FENCED,
    OwnerFenceCounts,
)
from kestrel_sovereign.telemetry import (
    fastapi_telemetry_config,
    load_http_trace_settings,
    setup_tracing,
)


def load_server_dotenv(package_dir: Path = Path(__file__).parent) -> None:
    """Load environment variables from the server's ``.env`` files.

    override=False: Don't clobber env vars already set by ProcessManager
    (e.g., KESTREL_DB_PATH is set per-agent in multi_agent mode). With
    override=False the FIRST source to define a key wins, so order is
    custody-critical: the resolved project home must be consulted BEFORE the
    current directory (#2468). A stray source-checkout ``.env`` in CWD must
    never shadow the KESTREL_DATA_KEY the agent's identity was encrypted under,
    or the server would boot with a key that cannot decrypt its own memory.

    Resolution order (first defined wins):
      1. <project_dir>/.env — the resolved project home (KESTREL_HOME, marker
         walk-up, or ~/.kestrel for pip-installed users). This is the home
         whose persisted KESTREL_DATA_KEY the identity was encrypted under;
         authoritative.
      2. CWD/.env — the directory the operator happened to launch from; only
         fills in keys the home did not define.
      3. <package_dir>/.env — legacy: source clones where someone dropped a
         .env next to the package source.
    python-dotenv silently no-ops on missing files, so all three calls are
    safe.

    ``KESTREL_SKIP_DOTENV=1`` reads none of them. A launcher that hands the
    server its complete environment sets it (``kestrel demo smoke``, #2682):
    because a missing key is not an exported one, ``override=False`` would
    otherwise refill every variable that launcher deliberately removed, from
    whichever of these files exists. Any other value is refused rather than
    read as "load", so a misspelled opt-out cannot silently load the files.
    """
    skip = os.environ.get(SKIP_DOTENV_ENV, "")
    if skip == "1":
        return
    if skip not in ("", "0"):
        raise ValueError(
            f"{SKIP_DOTENV_ENV}={skip!r}: expected '1' (load no .env file) "
            "or '0'/unset (load them)"
        )
    try:
        from kestrel_sovereign.paths import project_dir as _resolve_project_dir
        load_dotenv(_resolve_project_dir() / ".env", override=False)
    except Exception:
        # Resolver should never raise, but a .env load is best-effort: if
        # this somehow blows up we want the server to keep booting.
        pass
    load_dotenv(Path.cwd() / ".env", override=False)
    load_dotenv(package_dir / ".env", override=False)


load_server_dotenv()

from kestrel_sovereign.logging_config import (
    agent_name_var,
    correlation_id_var,
    resolve_correlation_id,
    session_id_var,
    setup_logging,
)
from kestrel_sovereign.multi_agent.config import host_registry_path, resolve_multi_agent_path
from kestrel_sovereign.paths import (
    AGENT_DB_PATH_ENV,
    runtime_path_env,
)

setup_logging()
logger = logging.getLogger(__name__)

# Security Configuration
API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)
security = HTTPBearer(auto_error=False)

# Auth-exempt feature UI static assets, matched precisely to the mount shape
# (/features/{slug}/static/…). Anchored + single-segment so a feature *API*
# route that merely contains a later "static" segment (e.g.
# /features/foo/api/static/secret) stays protected.
#
# The optional /api/agents/{id} prefix matters: in multi-agent host mode
# server:app itself owns the agents (app.state.agent_manager) and the browser
# hits /api/agents/{id}/features/{slug}/static/…. auth_middleware runs BEFORE
# MultiAgentAgentRoutingMiddleware strips that prefix (the strip middleware is
# innermost — added earliest — so it runs LAST), so auth sees the UN-stripped
# path here and the exemption must match it. In the separate-subprocess host.py
# topology the host strips the prefix and forwards /features/… to the agent, so
# the un-prefixed form is matched instead. This regex is identical to host.py's
# FEATURE_STATIC_ASSET_RE and covers both.
FEATURE_STATIC_ASSET_RE = re.compile(r"^(?:/api/agents/[^/]+)?/features/[^/]+/static/")

# Webhook dispatch paths that bypass API-key auth. Webhooks authenticate
# themselves (HMAC signature / bearer token) — an external caller (Stripe,
# GitHub, …) has no host API key. Matches the bare ``/webhooks/{name}`` form AND
# the per-agent ``/api/agents/{id}/webhooks/{name}`` form so an external, keyless
# caller can address a SPECIFIC agent's webhook on a heterogeneous multi-agent
# host (#2091/P3). Only webhook *dispatch* is exempted — webhook management is
# command-only (``!webhooks``), so no HTTP admin route is opened. (Moved here
# from the retired ``kestrel_sovereign.host`` when the legacy proxy host was
# consolidated onto ``server:app`` — issue #2382.)
WEBHOOK_PATH_RE = re.compile(r"^(?:/api/agents/[^/]+)?/webhooks/")

# Paths where API key query parameter auth is allowed
# (EventSource/SSE can't send headers, so these endpoints need query param auth).
# Both the canonical /api/agent/* paths and the deprecated /agent/* paths are
# allowed during the back-compat window (#871).
SSE_PATHS = {
    "/api/agent/notifications/sse",
    "/api/agent/stream",
    "/agent/notifications/sse",
    "/agent/stream",
}

# Stop receipts execute short primary-key lookups and serial inserts. One
# dedicated PostgreSQL connection keeps this evidence lane independent without
# consuming the host's operational/advisory pool budget a second time.
STOP_RECEIPT_POSTGRES_POOL_SIZE = 1


def _standalone_runtime_execution_custody(name, did, config):
    """Declare the built-in host's original PG runtime, not its wake claim.

    Tenant hosts (including Frinz) install their own immutable generation
    factory. The built-in server has process-owned runtimes, not tenant rows.
    SQLite retains its existing unbound semantics.
    """
    if os.environ.get("KESTREL_DB_BACKEND", "sqlite").lower() != "postgres":
        return None
    if not os.environ.get("KESTREL_DATABASE_URL"):
        return None
    from kestrel_sovereign.execution_custody import (
        ExecutionCustody,
        ProcessRuntimeExecutionFence,
    )
    return ExecutionCustody(ProcessRuntimeExecutionFence(agent_id=did))


def _set_startup_error(app: FastAPI, error: Optional[Exception]) -> None:
    """Persist startup failure state for diagnostics and health endpoints."""
    app.state.startup_error = str(error) if error else None


def _mandatory_feature_failure_record(
    agent_name: str,
    error: Exception,
) -> Optional[dict]:
    """Return a health-safe record for a typed sovereignty boot failure."""
    from kestrel_sovereign.features import MandatoryFeatureReadinessError

    if not isinstance(error, MandatoryFeatureReadinessError):
        return None
    return {
        "agent": agent_name,
        "feature": error.feature_name,
        "stage": error.stage,
        "error": str(error),
    }


def _identity_readiness_failure_record(
    agent_name: str,
    error: Exception,
) -> Optional[dict]:
    """Return a health-safe record for a blocked identity root of trust."""
    from kestrel_sovereign.identity.runtime_identity import (
        IdentityReadinessError,
    )

    if not isinstance(error, IdentityReadinessError):
        return None
    return {
        "agent": agent_name,
        "state": "blocked",
        "stage": error.stage,
        "failure": error.failure,
        "error_code": error.error_code,
        "cause_type": error.cause_type,
        "error": str(error),
    }


def _scheduler_readiness_failure_record(
    scope: str,
    error: BaseException,
    *,
    agent_name: Optional[str] = None,
) -> dict:
    """Return a non-sensitive scheduler readiness failure record.

    Scheduler identity/database errors often carry a local path or connection
    string.  They belong in logs, not in health output.  The authenticated
    endpoint receives the affected configured agent (when known), a stable
    operator action code, and exception class; public readiness receives only
    the aggregate 503 contract.
    """
    record = {
        "scope": scope,
        "state": "unavailable",
        "error_code": f"scheduler_{scope}_unavailable",
        "cause_type": type(error).__name__,
    }
    if agent_name is not None:
        record["agent"] = agent_name
    return record


def _latch_scheduler_readiness_failure(
    app: FastAPI,
    scope: str,
    error: BaseException,
    *,
    agent_name: Optional[str] = None,
) -> None:
    """Latch a scheduler safety outage until a new host lifecycle starts."""
    record = _scheduler_readiness_failure_record(
        scope,
        error,
        agent_name=agent_name,
    )
    failures = list(getattr(app.state, "scheduler_readiness_failures", ()))
    is_new = record not in failures
    if is_new:
        failures.append(record)
        app.state.scheduler_readiness_failures = failures
        logger.error(
            "Scheduler readiness failure (scope=%s, agent=%s, cause=%s)",
            scope,
            agent_name,
            type(error).__name__,
            exc_info=(type(error), error, error.__traceback__),
        )


def _is_enabled_scheduler_feature(name: object, feature: object) -> bool:
    """Return whether a feature-map entry is an active scheduler feature."""

    return (
        name == "SchedulerFeature"
        or type(feature).__name__ == "SchedulerFeature"
    ) and bool(getattr(feature, "enabled", True))


def _scheduler_runner_latch(runner: object) -> tuple[object, bool]:
    """A runner's latched failure and whether it clears itself (#3782).

    ``readiness_latch`` is one pair read in a single step: a probe runs on
    another thread from the runner, so reading the failure and its flag
    separately could pair a failure with a stale flag. A runner without it
    is never reconcilable.
    """

    latch = getattr(runner, "readiness_latch", None)
    if isinstance(latch, tuple) and len(latch) == 2:
        return latch[0], latch[1] is True
    if hasattr(type(runner), "readiness_latch"):
        return None, False
    return getattr(runner, "readiness_failure", None), False


def _latch_active_scheduler_runner_failures(
    app: FastAPI,
    agent,
    manager,
) -> None:
    """Promote live runner safety latches into the host readiness contract.

    A shared-PostgreSQL host owns a fleet runner, but each loaded
    ``SchedulerFeature`` may also have a scoped runner while the host is
    coming up or while a deployment topology changes.  Those runners cannot
    receive the app-owned callback at construction time.  Poll their explicit
    ``readiness_failure`` latch at the health boundary and persist only a
    sanitized record; a scheduler protocol/database outage must not look
    healthy merely because a sibling agent remains routable.

    A runner whose latch is reconcilable clears it itself once the claims
    behind it are settled (#3782). Its record is reported while the runner
    holds the latch, not for the host's lifetime.
    """

    reconciling: list[dict] = []
    # A runner that could not be inspected keeps its earlier record: an
    # unreadable inventory must never read as a recovered scheduler.
    inspected_all = True

    def promote(
        scope: str,
        runner: object,
        agent_name: Optional[str] = None,
    ) -> None:
        failure, reconcilable = _scheduler_runner_latch(runner)
        if not isinstance(failure, BaseException):
            return
        if reconcilable:
            record = _scheduler_readiness_failure_record(
                scope, failure, agent_name=agent_name
            )
            if record not in reconciling:
                reconciling.append(record)
            return
        _latch_scheduler_readiness_failure(
            app, scope, failure, agent_name=agent_name
        )

    candidates: list[tuple[str, object]] = []
    if agent is not None:
        candidates.append(("default", agent))
    if manager is not None:
        try:
            managed = manager.list_agents()
        except Exception:  # pragma: no cover - health must not crash
            logger.warning("Unable to inspect managed scheduler readiness", exc_info=True)
            managed = {}
            inspected_all = False
        if isinstance(managed, dict):
            candidates.extend(
                (name, candidate)
                for name, candidate in managed.items()
                if isinstance(name, str)
            )

    for agent_name, candidate in candidates:
        try:
            features = getattr(candidate, "features", None)
        except Exception:  # pragma: no cover - health must not crash
            logger.warning(
                "Unable to inspect scheduler features for %s",
                agent_name,
                exc_info=True,
            )
            inspected_all = False
            continue
        if not isinstance(features, dict):
            continue
        for name, feature in features.items():
            try:
                if not _is_enabled_scheduler_feature(name, feature):
                    continue
                runner = getattr(feature, "_runner", None)
                promote("runtime", runner, agent_name=agent_name)
            except Exception:  # pragma: no cover - health must not crash
                logger.warning(
                    "Unable to inspect scheduler runner for %s",
                    agent_name,
                    exc_info=True,
                )
                inspected_all = False
                continue

    host_runner = getattr(app.state, "host_scheduler_runner", None)
    if host_runner is not None:
        promote("protocol", host_runner)

    previous = list(getattr(app.state, "scheduler_reconciling_failures", ()))
    if not inspected_all:
        reconciling.extend(
            record for record in previous if record not in reconciling
        )
    for record in reconciling:
        if record not in previous:
            logger.error(
                "Scheduler readiness failure (scope=%s, agent=%s, cause=%s); "
                "it clears once the claims behind it are settled",
                record["scope"],
                record.get("agent"),
                record["cause_type"],
            )
    for record in previous:
        if record not in reconciling:
            logger.warning(
                "Scheduler readiness restored (scope=%s, agent=%s, cause=%s)",
                record["scope"],
                record.get("agent"),
                record["cause_type"],
            )
    app.state.scheduler_reconciling_failures = reconciling


def _scheduler_readiness_failures(app: FastAPI) -> list[dict]:
    """Every scheduler readiness failure the host currently reports.

    Latched records last for the host's lifetime; reconciling records last
    while their runner holds its latch. Call after
    ``_latch_active_scheduler_runner_failures`` so the second set is current.
    """

    failures = list(getattr(app.state, "scheduler_readiness_failures", ()))
    failures.extend(
        record
        for record in getattr(app.state, "scheduler_reconciling_failures", ())
        if record not in failures
    )
    return failures


def _active_scheduler_workers_available(app: FastAPI, agent, manager) -> bool:
    """Return false when an enabled scheduler lacks its topology's live worker."""

    runners = []
    host_worker_required = False
    candidates = [agent] if agent is not None else []
    if manager is not None:
        try:
            candidates.extend(manager.list_agents().values())
        except Exception:  # pragma: no cover - public health must not crash
            return False
    for candidate in candidates:
        try:
            features = getattr(candidate, "features", None)
        except Exception:  # pragma: no cover - public health must not crash
            logger.warning(
                "Unable to inspect scheduler worker availability",
                exc_info=True,
            )
            return False
        if not isinstance(features, dict):
            continue
        for name, feature in features.items():
            try:
                if not _is_enabled_scheduler_feature(name, feature):
                    continue
                runner = getattr(feature, "_runner", None)
                if runner is None:
                    if getattr(feature, "_polling_managed_by_host", False) is True:
                        host_worker_required = True
                        continue
                    return False
                if not hasattr(runner, "worker_available"):
                    return False
                runners.append(runner)
            except Exception:  # pragma: no cover - public health must not crash
                logger.warning(
                    "Unable to inspect scheduler worker availability",
                    exc_info=True,
                )
                return False
    try:
        host_runner = getattr(app.state, "host_scheduler_runner", None)
        if host_runner is None:
            if host_worker_required:
                return False
        else:
            if not hasattr(host_runner, "worker_available"):
                return False
            runners.append(host_runner)
        return all(
            getattr(runner, "worker_available", False) for runner in runners
        )
    except Exception:  # pragma: no cover - public health must not crash
        logger.warning(
            "Unable to inspect scheduler worker availability",
            exc_info=True,
        )
        return False


def _distributed_invocation_owner_status(agent) -> str:
    """Read the registry's current lifecycle state without invoking proxies."""

    try:
        namespace = vars(agent)
    except TypeError:  # pragma: no cover - health must not crash
        return OWNER_SELF_FENCED
    registry = namespace.get("_distributed_invocation_registry")
    if registry is None:
        return OWNER_HEALTHY
    try:
        status = registry.owner_lifecycle_status
    except Exception:  # pragma: no cover - health must not crash
        return OWNER_SELF_FENCED
    # Each known state reaches health as itself; anything else is unknown
    # and fails closed (#4295).
    return status if status in OWNER_LIFECYCLE_STATUSES else OWNER_SELF_FENCED


def _distributed_invocation_owner_text(agent, attribute: str) -> Optional[str]:
    """A non-blank string the agent's registry reports, read without proxies."""

    try:
        registry = vars(agent).get("_distributed_invocation_registry")
        text = getattr(registry, attribute, None)
    except Exception:  # pragma: no cover - health must not crash
        return None
    return text if isinstance(text, str) and text.strip() else None


def _distributed_invocation_owner_fence_reason(agent) -> Optional[str]:
    """The registry's named reason for a fenced owner, when it reports one."""

    return _distributed_invocation_owner_text(agent, "owner_fence_reason")


def _distributed_invocation_owner_heartbeat_down_reason(agent) -> Optional[str]:
    """Why an idle owner's heartbeat thread is down, when it reports one."""

    return _distributed_invocation_owner_text(agent, "owner_heartbeat_down_reason")


def _distributed_invocation_owner_fence_counts(agent) -> Optional[dict]:
    """The registry's fences by what they cancelled, as health details (#4295).

    ``None`` when the agent has no registry or it reports no counts.
    """

    try:
        registry = vars(agent).get("_distributed_invocation_registry")
        counts = getattr(registry, "owner_fence_counts", None)
    except Exception:  # pragma: no cover - health must not crash
        return None
    if not isinstance(counts, OwnerFenceCounts):
        return None
    return {
        "fences_cancelled_work": counts.cancelled_work,
        "fences_cancelled_nothing": counts.cancelled_nothing,
    }


def _distributed_invocation_owners_healthy(agent, manager) -> bool:
    """Whether every loaded agent's shared invocation owner can admit work.

    An idle owner whose heartbeat thread is down still admits (#4295): its
    detailed health warns, and readiness passes.
    """

    candidates = [agent] if agent is not None else []
    if manager is not None:
        try:
            candidates.extend(manager.list_agents().values())
        except Exception:  # pragma: no cover - public health must not crash
            return False
    for candidate in candidates:
        if (
            _distributed_invocation_owner_status(candidate)
            not in OWNER_ADMITTING_STATUSES
        ):
            return False
    return True


def _constitution_safe_mode_record(agent_name: str, agent) -> Optional[dict]:
    """Return a controlled operator-readiness record for a restricted agent."""
    safe_mode = getattr(agent, "_safe_mode", False) is True
    audit_pending = getattr(agent, "_constitution_audit_pending", False) is True
    replay_pending = getattr(agent, "_constitution_governing_replay_pending", False) is True
    if safe_mode:
        state = "safe_mode"
    elif replay_pending:
        state = "governing_replay_pending"
    elif audit_pending:
        state = "audit_pending"
    else:
        return None
    record = {"agent": agent_name, "state": state, "error_code": f"constitution_{state}"}
    entered_at = getattr(agent, "_safe_mode_entered_at", None)
    if isinstance(entered_at, datetime):
        record["entered_at"] = entered_at.isoformat()
    # Every cause that is true, not the first one an elif chain reaches.
    # Several can hold at once — an audit can fail AND the store be
    # unreachable — and the previous chain reported only the store, hiding a
    # constitutional violation Amendment III requires be reported. It also
    # made "integrity_restriction" the else branch, so a restriction with no
    # other explanation was reported to the Sovereign as a violation of their
    # constitution whether or not anything failed to verify (#2920).
    failures: list[str] = []
    if replay_pending:
        failures.append("governing_replay_pending")
    if audit_pending and not safe_mode:
        failures.append("startup_audit_required")
    if getattr(agent, "_constitution_state_load_error", None):
        failures.append("state_unavailable")
    if getattr(agent, "_constitution_state_persistence_pending", False):
        failures.append("state_not_persisted")
    # Every cause maps to its own name, independently. An elif chain here
    # dropped a recorded cause whenever another failure was already present,
    # and recognising only two of them reported the rest as "unrecorded" —
    # which is a claim about the record, not about the agent.
    _CAUSE_FAILURES = {
        "integrity": "integrity_restriction",
        "bootstrap": "bootstrap_incomplete",
        "state_unavailable": "state_unavailable",
        "state_not_persisted": "restricted_by_unsaved_state",
        "identity_missing": "identity_missing",
        "memory_unreadable": "memory_unreadable",
        "feature_lifecycle_uncertain": "feature_lifecycle_uncertain",
        "unrecorded": "cause_unrecorded",
    }
    cause = getattr(agent, "_safe_mode_cause", None)
    if safe_mode:
        named = _CAUSE_FAILURES.get(cause)
        if named is None:
            # Restricted with nothing recorded saying why. Named as such
            # rather than attributed to integrity: an absent cause is not
            # evidence of a violation.
            named = "cause_unrecorded"
        if named not in failures:
            failures.append(named)
    record["failures"] = failures
    # ``failure`` stays for readers that predate the list. It carries the
    # gravest active cause, so a client reading one string is never told
    # something milder than what is actually true.
    _SEVERITY = [
        "integrity_restriction",
        "governing_replay_pending",
        "identity_missing",
        "bootstrap_incomplete",
        "memory_unreadable",
        "feature_lifecycle_uncertain",
        "restricted_by_unsaved_state",
        "cause_unrecorded",
        "state_unavailable",
        "state_not_persisted",
        "startup_audit_required",
    ]
    record["failure"] = next(
        (f for f in _SEVERITY if f in failures), "integrity_restriction"
    )
    return record


def _constitution_safe_mode_records(agent, manager) -> list[dict]:
    """Collect restricted agents without leaking stored integrity reasons."""
    records: list[dict] = []
    seen: set[int] = set()
    if agent is not None:
        seen.add(id(agent))
        record = _constitution_safe_mode_record(
            getattr(agent, "_agent_name", None) or "default", agent
        )
        if record is not None:
            records.append(record)
    if manager is not None:
        for name, managed_agent in manager.list_agents().items():
            if id(managed_agent) in seen:
                continue
            seen.add(id(managed_agent))
            record = _constitution_safe_mode_record(name, managed_agent)
            if record is not None:
                records.append(record)
    return records


def _oauth_required(environ: Mapping[str, str] | None = None) -> bool:
    """Return whether OAuth is the required auth mode.

    Set KESTREL_REQUIRE_OAUTH=true in Cloud Run deploy scripts to force
    Google sign-in. When false (default, local dev), API key bootstrap
    is available and the frontend won't redirect to OAuth.

    This is the single source of truth for auth mode.
    """
    source = os.environ if environ is None else environ
    return source.get("KESTREL_REQUIRE_OAUTH", "").lower() in {
        "1", "true", "yes", "on"
    }


def _bootstrap_key_enabled() -> bool:
    """Localhost API-key bootstrap is available when OAuth is not required."""
    return not _oauth_required() and not is_a2a_transport_only_process()


def _is_fleet_host(app: FastAPI) -> bool:
    """Whether this process is a fleet (multi-agent) host.

    The lifespan's own verdict, recorded on ``app.state.fleet_host`` before it
    can fail, so a host whose startup failed before publishing its registry is
    still a fleet host here (#3904). A published manager or registry is the
    consequence of that verdict; it counts too, for an app whose fleet state
    was published without this lifespan.
    """
    state = app.state
    return (
        bool(getattr(state, "fleet_host", False))
        or getattr(state, "agent_manager", None) is not None
        or getattr(state, "multi_agent_config", None) is not None
    )


def _require_multi_agent_host_api_key(environ: Mapping[str, str]) -> str:
    """Return the out-of-band sovereign credential required by a fleet host.

    A runtime-generated key cannot be handed to local clients safely once
    managed peers share the host's loopback namespace. Fleet launchers and the
    server therefore meet on the project-provisioned key. OAuth authenticates
    an operator account but intentionally does not grant sovereign authority,
    so it cannot replace this mandate-holder credential. Localhost bootstrap
    remains a standalone-only compatibility lane.
    """
    api_key = normalize_api_key(environ.get("KESTREL_API_KEY")) or ""
    if api_key.strip():
        return api_key
    raise RuntimeError(
        "Multi-agent hosts require a stable KESTREL_API_KEY for sovereign "
        "authority, provisioned "
        "out of band; run `kestrel setup keys` before startup"
    )


def get_api_key(*, generate_if_missing: bool = True):
    """Get or generate the API key."""
    api_key = normalize_api_key(os.environ.get("KESTREL_API_KEY"))
    if not api_key and generate_if_missing:
        generated_key = secrets.token_urlsafe(32)
        os.environ["KESTREL_API_KEY"] = generated_key
        mark_ephemeral_sovereign_key(generated_key)
        logger.warning("⚠️  NO KESTREL_API_KEY SET. A temporary key has been generated.")
        logger.warning("Please set KESTREL_API_KEY in your environment for persistence.")
        return generated_key
    return api_key


async def verify_api_key(
    request: Request,
    api_key_header: Optional[str] = Security(api_key_header),
    token: Optional[HTTPAuthorizationCredentials] = Security(security)
):
    """Verify the API key from Header or Bearer token or query parameter.

    Note: This dependency is primarily used for OpenAPI documentation.
    The actual auth is handled by auth_middleware which supports query params for SSE.
    """
    if request.url.path == "/health":
        return True
    if SERVE_UI and request.url.path.startswith("/static"):
        return True

    from kestrel_sovereign.auth import AuthMethod

    caller = getattr(request.state, "caller", None)
    if caller is not None and caller.auth_method is AuthMethod.API_KEY:
        return True

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing API Key",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _is_webhook_receiver(receiver) -> bool:
    """Duck-typed webhook-receiver check (keeps core decoupled from the class).

    ``handle_webhook`` + ``webhooks`` is the whole required contract.
    ``record_refusal`` (auditing a refused ambiguous-ownership request,
    #3216) is optional: the dispatch router calls it only when present, so a
    receiver without it is still dispatched and still refused with the same
    404, just without an audit row of its own.
    """
    return (
        receiver is not None
        and hasattr(receiver, "handle_webhook")
        and hasattr(receiver, "webhooks")
    )


def _resolve_route_agent(scope, mount_agent):
    """Resolve which agent owns the request hitting a gated feature route.

    Prefers the per-request agent the multi-agent routing middleware attached
    to ``scope["state"]`` (so ``/api/agents/{name}/...`` resolves to the RIGHT
    agent), and falls back to the agent captured when the route was mounted
    (single-agent mode, where no per-request agent is set).
    """
    state = scope.get("state") or {}
    return state.get("agent") or mount_agent


def _current_feature_router(feature, signature: tuple):
    """Resolve the live router only while its complete mounted shape matches.

    FastAPI preserves included routers. Its public traversal provides the
    effective paths, including nested prefixes, without depending on the
    framework's private inclusion nodes or retaining a tenant's endpoints.
    """
    get_router = getattr(feature, "get_router", None)
    if not callable(get_router):
        return None
    router = get_router()
    if router is None or _feature_router_signature("", router) != signature:
        return None
    return router


def _stable_agent_did(agent) -> Optional[str]:
    """The agent's DID through the shared guard, or None when it has none.

    Used to recognise a mount owner that was reloaded under a new object.
    A test double with no string DID has no stable identity here and is
    only ever matched by object.
    """
    from kestrel_sovereign.features.storage_access import (
        AgentIdentityUnavailable,
        resolve_scoped_agent_did,
    )

    try:
        return resolve_scoped_agent_did(agent)
    except AgentIdentityUnavailable:
        return None


def _live_feature_router(agent, feature_name: str, signature: tuple):
    """The current router ``agent`` serves for one mounted router shape, or None.

    One check for "this agent still serves this route": the feature is
    present, enabled, and exposes the mounted shape now. The owner
    resolution and both request paths ask the same question; three copies
    of it drifted once already.
    """

    features = getattr(agent, "features", None) or {}
    feature = features.get(feature_name) if hasattr(features, "get") else None
    if feature is None or not bool(getattr(feature, "enabled", True)):
        return None
    return _current_feature_router(feature, signature)


def _resolve_live_route_agent(
    app: FastAPI,
    scope,
    mount_agent,
):
    """Resolve the explicit or original owner of a shared feature route.

    Request-scoped routing is authoritative.  For unprefixed routes, retain
    the original mount owner while it is managed — the same object, or the
    same agent reloaded under a new object (readiness rollback then retry,
    DELETE then re-create, a scheduler cold wake): the manager keeps one
    routing name per DID, so the DID is the owner's stable identity and the
    object is not. If the owner is gone, the unprefixed address is unbound.
    Only an explicit agent URL may select a different agent. Never inspect an
    unrelated plugin to silently reassign an address whose owner disappeared.

    This deliberately withdraws the one-survivor rebinding rule from
    #3240/#3216: withdrawing an agent must not transfer its address to another
    identity. A broken live owner's router contract raises a server error;
    it is not reported as an absent route or used to choose another owner.
    """

    state = scope.get("state") or {}
    scoped_agent = state.get("agent")
    manager = getattr(app.state, "agent_manager", None)
    if manager is None:
        return scoped_agent if scoped_agent is not None else mount_agent
    managed = manager.list_agents()
    managed_agents = tuple(
        managed.values() if hasattr(managed, "values") else (managed or ())
    )
    if scoped_agent is not None:
        # The routing middleware resolved this object before Starlette matched
        # the preserved dynamic route. DELETE or an authority-expiry fence can
        # win in between; the request prefix remains authoritative, so close
        # the route instead of invoking that stale object or rebinding to a peer.
        return (
            scoped_agent
            if any(current is scoped_agent for current in managed_agents)
            else None
        )
    if any(current is mount_agent for current in managed_agents):
        return mount_agent
    mount_did = _stable_agent_did(mount_agent)
    if mount_did is not None:
        reloaded = [
            current
            for current in managed_agents
            if _stable_agent_did(current) == mount_did
        ]
        if len(reloaded) == 1:
            return reloaded[0]
    return None


async def _feature_route_gone_response(scope, receive, send) -> None:
    """Emit the protocol-correct no-route response for a reload race."""

    if scope.get("type") == "websocket":
        await send({"type": "websocket.close", "code": 1008})
        return
    await Response(status_code=404)(scope, receive, send)


def _feature_route_shape(context) -> tuple:
    """The canonical effective shape for a native HTTP/WebSocket leaf."""
    return (
        type(context.original_route).__name__,
        context.path,
        tuple(sorted(context.methods or ())),
    )


def _feature_router_signature(feature_name: str, router) -> tuple:
    """Identify an entire native router, with effective nested route paths."""
    if not isinstance(router, APIRouter):
        raise TypeError("Feature.get_router() must return a FastAPI APIRouter or None")
    routes = tuple(
        _feature_route_shape(context)
        for context in iter_route_contexts(router.routes)
    )
    return (feature_name, router.prefix, routes)


class _LiveFeatureRouter(APIRouter):
    """Match a fixed API shape and dispatch through its current agent's router.

    FastAPI owns inclusion, dependencies, WebSockets, and route metadata. The
    host only gates the feature lifecycle and selects the current owner. A
    native parent keeps the app's dependency overrides and mount-time host
    dependencies; a replacement router always receives a new binding.
    """

    def __init__(self, app: FastAPI, router, feature_name: str, mount_agent):
        super().__init__()
        supported = (APIRoute, APIWebSocketRoute, StarletteRoute, StarletteWebSocketRoute)
        if any(
            not isinstance(context.original_route, supported)
            for context in iter_route_contexts(router.routes)
        ):
            raise TypeError("Feature routers must expose HTTP or WebSocket routes")
        # FastAPI serves frontend() fallbacks outside normal matches()/handle().
        # Its native low-priority traversal includes nested router fallbacks;
        # none may bypass the per-agent lifecycle boundary. Feature UI belongs
        # to the host's typed UI contribution contract instead.
        if next(router._iter_low_priority_routes(), None) is not None:
            raise TypeError("Feature frontend() routes must use get_ui_contributions()")
        self.include_router(router)
        self._bindings: dict[int, tuple[APIRouter, APIRouter]] = {}
        self._host_app = app
        self._feature_name = feature_name
        self._mount_agent = mount_agent
        self._signature = _feature_router_signature("", router)
        parent = app.router
        self._host_options = {
            "dependencies": list(parent.dependencies),
            "dependency_overrides_provider": app,
            "tags": list(parent.tags),
            "responses": dict(parent.responses),
            "callbacks": list(parent.callbacks),
            "deprecated": parent.deprecated,
            "include_in_schema": parent.include_in_schema,
            "default_response_class": parent.default_response_class,
            "generate_unique_id_function": parent.generate_unique_id_function,
            "strict_content_type": parent.strict_content_type,
        }

    @property
    def registration_key(self) -> tuple:
        """The exact shared mount this lifecycle owns, including feature name."""
        return (self._feature_name, *self._signature[1:])

    def _current_router(self, scope):
        agent = _resolve_live_route_agent(
            self._host_app, scope, self._mount_agent,
        )
        router = _live_feature_router(agent, self._feature_name, self._signature)
        return (agent, router) if router is not None else None

    async def handle(self, scope, receive, send):
        # A feature can disappear after matching, before dispatch.
        current = self._current_router(scope)
        if current is None:
            await _feature_route_gone_response(scope, receive, send)
            return
        agent, source = current
        # Keep one native binding per live agent. Alternating tenants reuse
        # their own handlers; fresh factories still replace their own binding.
        # Prune withdrawn agents so churn cannot retain an unbounded fleet.
        agent_key = id(agent)
        live_keys = {id(current_agent) for current_agent in _iter_current_agents(self._host_app)}
        live_keys.add(agent_key)
        for retired in self._bindings.keys() - live_keys:
            del self._bindings[retired]
        binding = self._bindings.get(agent_key)
        if binding is None or binding[0] is not source:
            bound = APIRouter(**self._host_options)
            bound.include_router(source)
            binding = (source, bound)
            self._bindings[agent_key] = binding
        await binding[1].handle(scope, receive, send)


@dataclass(frozen=True)
class _LiveFeatureRoute(RouteContext):
    """A fixed native API context whose match and dispatch share a live gate.

    Include the source through FastAPI first, retaining its complete native
    metadata. Publish only the resulting API leaf contexts to the
    host; later source-router mutations cannot publish ungated frontend groups.
    """

    native: RouteContext = dataclass_field(kw_only=True, repr=False, compare=False)
    lifecycle: _LiveFeatureRouter = dataclass_field(kw_only=True, repr=False, compare=False)

    @classmethod
    def bind(cls, native: RouteContext, lifecycle: _LiveFeatureRouter):
        # Forward the public dataclass as a whole, including FastAPI's opaque
        # effective context. Never reconstruct route/dependency metadata here.
        values = {
            item.name: getattr(native, item.name)
            for item in fields(RouteContext) if item.init
        }
        return cls(**values, native=native, lifecycle=lifecycle)

    def matches(self, scope):
        matched = self.native.matches(scope)
        if matched[0] is Match.NONE:
            return matched
        if self.lifecycle._current_router(scope) is None:
            return Match.NONE, {}
        return matched

    async def handle(self, scope, receive, send):
        await self.lifecycle.handle(scope, receive, send)


def _mount_feature_routers(app: FastAPI, *, agents=None) -> None:
    """Mount routers contributed by discovered features.

    After agent initialization, iterate over all registered features and
    call ``feature.get_router()``. If a feature returns a router, include
    it in the FastAPI app. This allows feature packages (voice, spawn,
    observability, etc.) to contribute HTTP endpoints dynamically.

    Each contributed router is wrapped by :class:`_LiveFeatureRouter` so that
    disabling or removing the owning feature at runtime makes its routes 404
    without unmounting them — the Bridge router, for instance, stops serving
    the moment its feature is disabled and resumes on re-enable, with no
    duplicate routes (kestrel-sovereign#2522).

    Tracks the number of routes added so they can be removed on shutdown
    via ``_unmount_feature_routers``.
    """
    routes_before = len(app.routes)
    mounted = []
    mounted_keys = set(getattr(app.state, "_feature_router_keys", ()))

    def _collect_routers_from_agent(agent) -> None:
        features = getattr(agent, "features", {})
        if not features:
            return
        for name, feature in features.items():
            # Webhook receivers are NOT mounted per-feature here — they are
            # served by ONE shared, live /webhooks/{name} dispatch router
            # (below) whose receiver set is re-scanned per request and filtered
            # to enabled features, so a disabled feature's webhooks stop
            # dispatching without a stale startup snapshot (#2089/#2522).
            if _is_webhook_receiver(getattr(feature, "receiver", None)):
                continue
            try:
                router = feature.get_router()
                if router is None:
                    continue
                router_key = _feature_router_signature(name, router)
                if router_key in mounted_keys:
                    continue
                # Treat router validation/inclusion as an atomic mount: never
                # retain a partial, ungated feature contribution.
                with atomic_router_inclusion(app) as routes_before_include:
                    lifecycle = _LiveFeatureRouter(app, router, name, agent)
                    app.include_router(lifecycle)
                    contexts = list(iter_route_contexts(app.routes[routes_before_include:]))
                    app.routes[routes_before_include:] = [
                        _LiveFeatureRoute.bind(context, lifecycle) for context in contexts
                    ]
                mounted_keys.add(router_key)
                mounted.append(name)
            except Exception as exc:
                logger.warning("Failed to mount router from feature %s: %s", name, exc)

    if agents is None:
        # Single-agent mode
        agent = getattr(app.state, "agent", None)
        if agent is not None:
            _collect_routers_from_agent(agent)

        # Multi-agent mode — mount routers from all loaded agents
        manager = getattr(app.state, "agent_manager", None)
        if manager is not None:
            for agent_name in manager.list_agents():
                agent = manager.get_agent(agent_name)
                if agent is not None:
                    _collect_routers_from_agent(agent)
    else:
        for agent in agents:
            if agent is not None:
                _collect_routers_from_agent(agent)

    # Mount one cross-agent webhook dispatch router with a LIVE, scope-aware
    # receiver provider. It re-scans the current agents' ENABLED features on
    # every request (not a startup-captured list), so a webhook stops
    # dispatching the instant its feature is disabled and resumes when
    # re-enabled — the exact "startup-captured receivers still process requests
    # even when disabled" bug (#2522). The provider also honours the
    # request-scoped target agent: an agent-prefixed
    # /api/agents/{name}/webhooks/{name} request sees ONLY that agent's enabled
    # receivers (so it can't dispatch to another agent's identically-named
    # webhook), while the unprefixed /webhooks/{name} form aggregates across
    # every agent (#2522) and the router refuses a name that more than one of
    # them owns, so iteration order never picks the target (#3216). Mounted
    # when at least one enabled webhook receiver exists at startup; the
    # provider itself stays live thereafter.
    candidate_webhook_receivers = []
    if agents is not None:
        for candidate in agents:
            if candidate is not None:
                candidate_webhook_receivers.extend(
                    _agent_webhook_receivers(candidate)
                )
    if (
        _live_webhook_receivers(app) or candidate_webhook_receivers
    ) and not getattr(app.state, "_feature_webhook_dispatch_mounted", False):
        try:
            from kestrel_sovereign.features.webhooks.receiver import (
                build_webhook_dispatch_router,
            )

            app.include_router(
                build_webhook_dispatch_router(
                    lambda agent=None: _live_webhook_receivers(app, agent)
                )
            )
            app.state._feature_webhook_dispatch_mounted = True
            mounted.append("webhooks")
        except Exception as exc:
            logger.warning("Failed to mount webhook dispatch router: %s", exc)

    # Retain the concrete route objects, rather than just a trailing count.
    # Lifespan restarts and test harnesses can call this helper more than once
    # before an outer teardown runs.  A single count would be overwritten by
    # the later mount and leave the earlier routes behind; object ownership
    # lets ``_unmount_feature_routers`` remove every batch it owns.
    added_routes = list(app.routes[routes_before:])
    tracked_routes = list(getattr(app.state, "_feature_routes", ()))
    tracked_routes.extend(added_routes)
    app.state._feature_routes = tracked_routes
    app.state._feature_router_keys = mounted_keys
    # Kept for compatibility with any external diagnostics that surface the
    # old state field.  Teardown uses ``_feature_routes`` as its authority.
    app.state._feature_route_count = len(tracked_routes)

    # FastAPI memoizes the generated schema. A scheduler cold wake can mount a
    # feature router after a client has already fetched /openapi.json, so leave
    # no stale schema that omits the newly reachable API surface.
    if added_routes:
        app.openapi_schema = None

    if mounted:
        logger.info("Dynamically mounted routers from features: %s", ", ".join(mounted))


def _iter_current_agents(app: FastAPI):
    """Yield every agent currently loaded on the app (single- or multi-agent)."""
    agent = getattr(app.state, "agent", None)
    if agent is not None:
        yield agent
    manager = getattr(app.state, "agent_manager", None)
    if manager is not None:
        for agent_name in manager.list_agents():
            resolved = manager.get_agent(agent_name)
            if resolved is not None:
                yield resolved


def _agent_webhook_receivers(agent) -> list:
    """Enabled webhook receivers contributed by a SINGLE agent's features.

    Deduplicated by identity; a disabled/removed feature's receiver is dropped.
    """
    receivers: list = []
    seen: set[int] = set()
    features = getattr(agent, "features", {}) or {}
    for feature in features.values():
        if not bool(getattr(feature, "enabled", True)):
            continue
        receiver = getattr(feature, "receiver", None)
        if _is_webhook_receiver(receiver) and id(receiver) not in seen:
            seen.add(id(receiver))
            receivers.append(receiver)
    return receivers


def _live_webhook_receivers(app: FastAPI, agent=None) -> list:
    """Collect webhook receivers from currently ENABLED features (live).

    Re-scanned on every webhook request by the dispatch router, so a
    disabled/removed feature's receiver is dropped and a re-enabled feature's
    receiver reappears — no stale startup closure.

    Request/scope-aware (kestrel-sovereign#2522): when ``agent`` is provided —
    the target agent the multi-agent routing middleware resolved for an
    agent-prefixed ``/api/agents/{name}/webhooks/{name}`` request — ONLY that
    agent's enabled receivers are returned, so an agent-prefixed request can
    never dispatch to another agent's webhook (e.g. A's feature disabled while
    B enables the same webhook name). When ``agent`` is ``None`` (the
    unprefixed ``/webhooks/{name}`` form, or single-agent mode) the aggregate
    of every current agent's enabled receivers is returned. Deduplicated by
    identity because one receiver can be reached through multiple agents.
    The dispatch router refuses a name owned by more than one receiver in
    the returned set (#3216); this provider only decides the scope. The
    dedupe is by ``id()``, never ``==``: a receiver is admitted on a
    two-attribute duck-typed contract, and an out-of-tree class with value
    equality (a dataclass, a pydantic model) would otherwise collapse two
    distinct owners into one and hand the target back to iteration order.
    """
    if agent is not None:
        return _agent_webhook_receivers(agent)

    receivers: list = []
    seen: set[int] = set()
    for current in _iter_current_agents(app):
        for receiver in _agent_webhook_receivers(current):
            if id(receiver) not in seen:
                seen.add(id(receiver))
                receivers.append(receiver)
    return receivers


def _unmount_feature_routers(app: FastAPI) -> None:
    """Remove dynamically-mounted feature routes added by ``_mount_feature_routers``.

    This prevents route accumulation when the app lifespan restarts
    (e.g. across TestClient sessions in the same pytest process).
    """
    tracked_routes = tuple(getattr(app.state, "_feature_routes", ()))
    if tracked_routes:
        tracked_ids = {id(route) for route in tracked_routes}
        app.routes[:] = [
            route for route in app.routes if id(route) not in tracked_ids
        ]
        logger.info(
            "Removed %d dynamically-mounted feature routes", len(tracked_routes)
        )
        # The cached schema can still describe these endpoints after their
        # owning feature routes are gone. Rebuild it on the next OpenAPI read.
        app.openapi_schema = None
    app.state._feature_routes = []
    app.state._feature_route_count = 0
    app.state._feature_router_keys = set()
    app.state._feature_webhook_dispatch_mounted = False


def _mount_feature_ui_assets(app: FastAPI, *, agents=None) -> None:
    """Mount per-feature static asset directories (#2043).

    A feature that returns a ``UIContributions`` with a ``static_dir`` from
    ``get_ui_contributions()`` gets that directory served at
    ``/features/{name}/static/`` — so a pip-installed, out-of-tree feature can
    ship its own frontend JS/CSS without the assets living in core ``static/``.
    The manifest served at ``GET /api/ui/contributions`` references these mounts.

    Mounted BEFORE ``_mount_feature_routers`` so the feature routers remain the
    trailing block its index-based ``_unmount`` deletes; these mounts are removed
    by object identity in ``_unmount_feature_ui_assets``.

    NOT gated on ``SERVE_UI`` (unlike the core ``/static`` SPA mount): a feature's
    assets are served by the agent that owns them even in multi-agent host mode,
    where the agent runs with ``KESTREL_SERVE_UI=false`` and the host proxies the
    browser's pinned ``/api/agents/{id}/features/{slug}/static/...`` import to it.
    Gating the mount on ``SERVE_UI`` would 404 that import on every host agent —
    the auth exemption alone (see ``auth_middleware``) is not enough (#2048).
    """
    from kestrel_sovereign.ui_contributions import feature_static_mounts

    seen: set = set()
    mounted_paths = set(getattr(app.state, "_feature_ui_mount_paths", ()))
    pending: list = []

    def _collect(agent) -> None:
        # include_disabled=True: mount every feature that declares a static_dir,
        # even one that starts disabled, so enabling it at runtime from the
        # Feature Store serves its JS without a restart (the runtime-enable 404,
        # #2048). The manifest at GET /api/ui/contributions still lists only
        # enabled features, so a disabled feature's mount is dormant until enabled.
        for mount_path, directory in feature_static_mounts(agent, include_disabled=True):
            if mount_path in seen or mount_path in mounted_paths:
                continue
            seen.add(mount_path)
            pending.append((mount_path, directory))

    if agents is None:
        agent = getattr(app.state, "agent", None)
        if agent is not None:
            _collect(agent)
        manager = getattr(app.state, "agent_manager", None)
        if manager is not None:
            for agent_name in manager.list_agents():
                a = manager.get_agent(agent_name)
                if a is not None:
                    _collect(a)
    else:
        for agent in agents:
            if agent is not None:
                _collect(agent)

    added = []
    for mount_path, directory in pending:
        try:
            app.mount(
                mount_path,
                StaticFiles(directory=directory),
                name=f"feature-ui:{mount_path}",
            )
            added.append(app.routes[-1])
            mounted_paths.add(mount_path)
        except Exception as exc:  # noqa: BLE001 - never block startup on one feature
            logger.warning("Failed to mount feature UI assets at %s: %s", mount_path, exc)

    existing = list(getattr(app.state, "_feature_ui_mounts", ()))
    existing.extend(added)
    app.state._feature_ui_mounts = existing
    app.state._feature_ui_mount_paths = mounted_paths
    if added:
        logger.info(
            "Mounted feature UI asset dirs: %s",
            ", ".join(m for m, _ in pending),
        )


def _unmount_feature_ui_assets(app: FastAPI) -> None:
    """Remove feature static mounts added by ``_mount_feature_ui_assets``.

    Removes by route object identity (not trailing index) so it is robust to
    other dynamic routes added after it within the same lifespan.
    """
    added = getattr(app.state, "_feature_ui_mounts", None)
    if not added:
        return
    for route in added:
        try:
            app.routes.remove(route)
        except ValueError:
            pass
    app.state._feature_ui_mounts = []
    app.state._feature_ui_mount_paths = set()


def _active_local_peer_host_url(app: FastAPI) -> Optional[str]:
    """Return the local peer URL from the host's effective listen settings."""

    config = getattr(app.state, "multi_agent_config", None)
    host = getattr(config, "host", None)
    port = getattr(host, "port", None)
    if isinstance(port, int) and 0 < port <= 65535:
        # A wildcard listener is reachable through loopback from the local
        # peer adapter. Do not advertise 0.0.0.0/:: as an HTTP client target.
        bind = getattr(host, "bind", None)
        hostname = (
            bind
            if isinstance(bind, str) and bind not in {"", "0.0.0.0", "::"}
            else "localhost"
        )
        if ":" in hostname and not hostname.startswith("["):
            hostname = f"[{hostname}]"
        return f"http://{hostname}:{port}"
    explicit_url = os.environ.get("KESTREL_HOST_URL")
    return explicit_url.rstrip("/") if explicit_url else None


def _hosted_peer_directory_context(
    app: FastAPI,
    agent,
    *,
    manager=None,
    preserve_directory: bool = False,
) -> tuple[object, object]:
    """Return the effective directory pair for one hosted agent's A2A policy.

    ``PeersFeature`` owns the local-host directory after feature
    initialization. Its startup snapshot can predate generated API-key auth,
    explicit multi-agent config discovery, or a platform ``PORT`` override.
    Rebuild only that local directory from the active host state before freezing
    the hosted policy. An injected scoped router remains authoritative.
    Single-agent/process startup explicitly preserves its existing parent
    directory; the optional manager reference does not determine server mode.

    Agents without a Peers feature retain the explicit construction-injection
    seam. A present Peers feature is authoritative: a missing or malformed
    live context rejects delivery instead of falling back to stale attrs.
    """

    from kestrel_sovereign.features.peers.directory import resolve_agent_peer_directory_context

    effective = resolve_agent_peer_directory_context(agent)
    peer_feature = effective.feature
    if peer_feature is not None:
        if effective.router is not None:
            router, requester = effective.router, effective.requester
            from kestrel_sovereign.features.peers.directory import (
                LocalHostPeerDirectory,
            )

            # Never replace an explicitly injected user-scoped router with
            # global local-host discovery. Only the local directory client is
            # rebuilt from the active host config/auth state.
            if not isinstance(router, LocalHostPeerDirectory) or preserve_directory:
                # A single-agent/process host already has an explicit directory
                # origin. Keep that parent roster and its existing native factory.
                return router, requester

        host_url = _active_local_peer_host_url(app)
        if host_url is None:
            return None, None
        refresh = getattr(peer_feature, "refresh_local_host_peer_directory", None)
        if not callable(refresh):
            return None, None
        native_session_factory = None
        if manager is not None:
            import httpx

            from kestrel_sovereign.a2a.native_publication import (
                open_hosted_native_peer_session,
            )
            from kestrel_sovereign.features.peers.directory import (
                PEER_CONNECT_TIMEOUT,
                PEER_READ_TIMEOUT,
            )

            def native_session_factory(requester, peer):
                return open_hosted_native_peer_session(
                    app, manager, sender=agent, requester=requester, peer=peer,
                    timeout=httpx.Timeout(connect=PEER_CONNECT_TIMEOUT,
                        read=PEER_READ_TIMEOUT, write=PEER_READ_TIMEOUT,
                        pool=PEER_CONNECT_TIMEOUT),
                )




        refreshed = refresh(
            host_url=host_url,
            transport_key=ensure_a2a_transport_key(),
            native_session_factory=native_session_factory,
        )
        return refreshed if refreshed is not None else (None, None)
    return effective.router, effective.requester


async def _prepare_native_mcp(app: FastAPI, agent, routing_key: str, environment=None, *, manager=None):
    """Opt in explicitly; ordinary Core startup does not import the optional SDK."""
    from kestrel_sovereign.mcp_server.policy import MCPServerPolicy

    environment = dict(os.environ if environment is None else environment)
    policy = MCPServerPolicy.from_environment(environment)
    if policy is None:
        return None
    from kestrel_sovereign.mcp_server.publication import NativeMCPPublication

    return await NativeMCPPublication.prepare(app, agent, routing_key, policy,
        sovereign_key=lambda: get_api_key(generate_if_missing=False), manager=manager)


async def _onboard_single_agent_mcp(app: FastAPI, agent, environment=None):
    publication = await _prepare_native_mcp(app, agent, agent.did, environment)
    if publication is None:
        return None
    try:
        publication.publish()
        return publication
    except BaseException as original:
        try:
            await publication.close()
        except BaseException as retirement:  # noqa: BLE001 - retain original publication and physical retirement failures
            raise execution_finite_error(original, retirement, retain_originals=True) from None
        raise


async def _onboard_single_agent_native(app: FastAPI, agent, environment=None):
    """Bind the same native contract to one ready standalone/process runtime."""
    from kestrel_sovereign.a2a.inbound_authorization import (
        install_a2a_inbound_sender_authorizer,
        mark_a2a_inbound_scoped_policy,
    )
    from kestrel_sovereign.a2a.native_publication import NativeHostingConfiguration
    from kestrel_sovereign.a2a.native_standalone import (
        prepare_single_agent_native_publication,
        validate_native_peer_policy,
    )

    environment = dict(os.environ if environment is None else environment)
    peer_policy = validate_native_peer_policy(environment, fleet_host=False)
    if NativeHostingConfiguration.from_environment(environment, fleet_host=False) is None:
        return None
    if peer_policy is None:
        router, requester = _hosted_peer_directory_context(
            app, agent, preserve_directory=True
        )
        agent.peer_directory_router, agent.peer_requester = router, requester
        mark_a2a_inbound_scoped_policy(agent, required=True)
        if getattr(agent, "a2a_inbound_sender_authorizer", None) is None:
            process_resolver = getattr(agent, "_a2a_process_did_resolver", None)
            sender_id_resolver = (
                process_resolver.directory_agent_id if process_resolver is not None
                else lambda signing_did: signing_did
            )
            install_a2a_inbound_sender_authorizer(None, recipient=agent, sender_id_resolver=sender_id_resolver)
    # Isolation must validate the untouched candidate, including revoked
    # injection evidence. Only the canonical factory may install its scope.
    publication = await prepare_single_agent_native_publication(app, agent, environment)
    from kestrel_sovereign.features.peers.directory import (
        PEER_CONNECT_TIMEOUT,
        PEER_READ_TIMEOUT,
        LocalHostPeerDirectory,
    )

    router = getattr(agent, "peer_directory_router", None)
    process_resolver = getattr(agent, "_a2a_process_did_resolver", None)
    if (process_resolver is not None and isinstance(router, LocalHostPeerDirectory)
            and not router.has_native_session_factory):
        import httpx

        from kestrel_sovereign.a2a.native_standalone import (
            open_process_native_peer_session,
        )

        owner = agent._native_a2a_runtime_authority

        def session_factory(selected, peer):
            return open_process_native_peer_session(
                owner,
                resolver=process_resolver,
                requester=selected,
                peer=peer,
                timeout=httpx.Timeout(
                    connect=PEER_CONNECT_TIMEOUT, read=PEER_READ_TIMEOUT,
                    write=PEER_READ_TIMEOUT, pool=PEER_CONNECT_TIMEOUT,
                ),
            )

        router.bind_native_session_factory(session_factory)
    return publication


async def _onboard_host_registered_agent(
    app: FastAPI,
    manager,
    name: str,
    agent,
) -> Callable[[], Awaitable[None]]:
    """Apply host-owned integration to a private, verified agent candidate.

    Initial fleet startup and scheduler cold wakes share ``AgentManager``'s
    prepublication seam.  Keeping this work in the app (rather than the
    scheduler) makes a dynamically loaded tenant indistinguishable from an
    autostart tenant for same-host A2A verification and feature HTTP/UI
    exposure.  Failure is intentionally propagated to the manager, which
    discards the partially onboarded agent instead of dispatching work to an
    incompletely integrated tenant. Feature-route gates resolve through the
    manager and therefore remain closed until the later registration commit.
    """
    from kestrel_sovereign.a2a.native_standalone import validate_native_peer_policy

    validate_native_peer_policy(os.environ, fleet_host=True)
    from kestrel_sovereign.a2a.did_registry import install_a2a_did_resolver
    from kestrel_sovereign.a2a.inbound_authorization import (
        install_a2a_inbound_sender_authorizer,
        mark_a2a_inbound_scoped_policy,
    )
    from kestrel_sovereign.a2a.native_publication import (
        prepare_hosted_native_publication,
    )

    missing = object()
    rollback_state_fields = (
        "_feature_routes",
        "_feature_route_count",
        "_feature_router_keys",
        "_feature_webhook_dispatch_mounted",
        "_feature_ui_mounts",
        "_feature_ui_mount_paths",
    )
    initially_missing_state_fields = {
        field
        for field in rollback_state_fields
        if getattr(app.state, field, missing) is missing
    }
    prior_route_ids = {id(route) for route in app.routes}
    prior_openapi_schema = app.openapi_schema
    prior_feature_route_ids = {
        id(route) for route in getattr(app.state, "_feature_routes", ())
    }
    prior_router_keys = set(
        getattr(app.state, "_feature_router_keys", ())
    )
    prior_ui_mount_ids = {
        id(route) for route in getattr(app.state, "_feature_ui_mounts", ())
    }
    prior_ui_mount_paths = set(
        getattr(app.state, "_feature_ui_mount_paths", ())
    )
    prior_webhook_mounted = bool(
        getattr(app.state, "_feature_webhook_dispatch_mounted", False)
    )
    prior_demo_mode = getattr(app.state, "demo_mode", missing)
    prior_managed_agent_ids = {
        id(current) for current in manager.list_agents().values()
    }
    owned_route_ids: set[int] = set()
    owned_feature_route_ids: set[int] = set()
    owned_router_keys: set[tuple] = set()
    owned_router_route_ids: dict[tuple, set[int]] = {}
    owned_ui_mount_ids: set[int] = set()
    owned_ui_mount_paths: set[str] = set()
    owned_ui_mount_route_ids: dict[str, set[int]] = {}
    owns_webhook_dispatch = False
    native_publication = None
    agent_fields = (
        "_scoped_policy_required",
        "_a2a_host_manager",
        "a2a_did_resolver",
        "a2a_inbound_sender_authorizer",
        "_native_a2a_publication",
        "_native_mcp_publication",
    )
    prior_agent_state = {
        field: vars(agent).get(field, missing)
        for field in agent_fields
    }

    async def rollback_host_onboarding() -> None:
        """Remove only app/agent state introduced by this private candidate."""
        current_mcp = vars(agent).get("_native_mcp_publication")
        if current_mcp is not None and current_mcp is not prior_agent_state["_native_mcp_publication"]:
            # Preparation can retain an original failed close before this hook
            # receives its return value. Never erase that still-owned handle.
            await agent._close_native_mcp_publication()
        if native_publication is not None:
            native_publication.withdraw()

        current_agents = dict(manager.list_agents())
        other_agent_map = {
            current_name: current
            for current_name, current in current_agents.items()
            if current is not agent
        }
        other_agents = list(other_agent_map.values())

        # A later agent can reuse a router/static/webhook mount first created
        # by this candidate. Transfer that shared physical mount instead of
        # deleting it; gates and live receiver lookup already resolve the
        # request to the current owning agent.
        shared_router_keys: set[tuple] = set()
        for current in other_agents:
            for feature_name, feature in (
                getattr(current, "features", {}) or {}
            ).items():
                if _is_webhook_receiver(getattr(feature, "receiver", None)):
                    continue
                try:
                    router = feature.get_router()
                except Exception:
                    continue
                # An invalid contribution was refused at mount time and
                # cannot own a shared physical mount during rollback.
                if isinstance(router, APIRouter):
                    key = _feature_router_signature(feature_name, router)
                    if key in owned_router_keys:
                        shared_router_keys.add(key)
        shared_ui_paths: set[str] = set()
        if owned_ui_mount_paths:
            from kestrel_sovereign.ui_contributions import feature_static_mounts

            for current in other_agents:
                for mount_path, _directory in feature_static_mounts(
                    current,
                    include_disabled=True,
                ):
                    if mount_path in owned_ui_mount_paths:
                        shared_ui_paths.add(mount_path)
        preserve_webhook = owns_webhook_dispatch and any(
            _agent_webhook_receivers(current) for current in other_agents
        )
        preserved_route_ids: set[int] = set()
        for key in shared_router_keys:
            preserved_route_ids.update(owned_router_route_ids.get(key, ()))
        for mount_path in shared_ui_paths:
            preserved_route_ids.update(
                owned_ui_mount_route_ids.get(mount_path, ())
            )
        if preserve_webhook:
            preserved_route_ids.update(
                id(route)
                for route in app.routes
                if id(route) in owned_feature_route_ids
                and any(
                    "webhook" in str(context.path).lower()
                    for context in iter_route_contexts([route])
                )
            )

        removable_route_ids = owned_route_ids - preserved_route_ids
        app.routes[:] = [
            route for route in app.routes if id(route) not in removable_route_ids
        ]

        tracked_routes = [
            route
            for route in getattr(app.state, "_feature_routes", ())
            if id(route) not in (
                owned_feature_route_ids - preserved_route_ids
            )
        ]
        app.state._feature_routes = tracked_routes
        app.state._feature_route_count = len(tracked_routes)
        current_router_keys = set(
            getattr(app.state, "_feature_router_keys", ())
        )
        current_router_keys.difference_update(
            owned_router_keys - shared_router_keys
        )
        app.state._feature_router_keys = current_router_keys

        current_ui_mounts = [
            route
            for route in getattr(app.state, "_feature_ui_mounts", ())
            if id(route) not in (owned_ui_mount_ids - preserved_route_ids)
        ]
        app.state._feature_ui_mounts = current_ui_mounts
        current_ui_paths = set(
            getattr(app.state, "_feature_ui_mount_paths", ())
        )
        current_ui_paths.difference_update(
            owned_ui_mount_paths - shared_ui_paths
        )
        app.state._feature_ui_mount_paths = current_ui_paths
        if owns_webhook_dispatch and not preserve_webhook:
            app.state._feature_webhook_dispatch_mounted = prior_webhook_mounted

        empty_state_fields = {
            "_feature_routes": not tracked_routes,
            "_feature_route_count": not tracked_routes,
            "_feature_router_keys": not current_router_keys,
            "_feature_webhook_dispatch_mounted": not bool(
                getattr(
                    app.state,
                    "_feature_webhook_dispatch_mounted",
                    False,
                )
            ),
            "_feature_ui_mounts": not current_ui_mounts,
            "_feature_ui_mount_paths": not current_ui_paths,
        }
        for field in initially_missing_state_fields:
            if empty_state_fields[field]:
                try:
                    delattr(app.state, field)
                except (AttributeError, KeyError):
                    pass

        remaining_route_ids = {id(route) for route in app.routes}
        app.openapi_schema = (
            prior_openapi_schema
            if remaining_route_ids == prior_route_ids
            else None
        )

        later_agents = [
            current
            for current in other_agents
            if id(current) not in prior_managed_agent_ids
        ]
        if later_agents:
            from kestrel_sovereign.security.demo_isolation import (
                classify_server_mode,
            )

            app.state.demo_mode = classify_server_mode(other_agent_map)
        elif prior_demo_mode is missing:
            try:
                delattr(app.state, "demo_mode")
            except (AttributeError, KeyError):
                pass
        else:
            app.state.demo_mode = prior_demo_mode
        for field, value in prior_agent_state.items():
            if value is missing:
                vars(agent).pop(field, None)
            else:
                setattr(agent, field, value)

    # Seed rollback custody before the first mutation so a hook exception is
    # cleaned by AgentManager even though this coroutine cannot return it.
    agent._host_onboarding_rollback = rollback_host_onboarding

    federated = os.environ.get("KESTREL_A2A_FEDERATED_DID", "").lower() in (
        "1", "true", "yes",
    )
    # Every agent reaching this hook is hosted by AgentManager, even when its
    # PeersFeature uses the local adapter and therefore has no injected
    # router/requester fields on KestrelAgent. Record hosted policy
    # unconditionally and retain the manager that owns the atomic A2A
    # topology/commit lease. Standalone agents never pass this hook.
    mark_a2a_inbound_scoped_policy(agent, required=True)
    agent._a2a_host_manager = manager
    # A cold wake receives its own verification resolver and explicit inbound
    # authorization seam. Existing agents retain their recipient-scoped
    # objects, whose live manager views see this new peer without replacing
    # their authorization context.
    install_a2a_did_resolver(
        manager,
        recipient=agent,
        federated_fallback=federated,
    )
    install_a2a_inbound_sender_authorizer(manager, recipient=agent)
    peer_router, peer_requester = _hosted_peer_directory_context(
        app,
        agent,
        manager=manager,
    )
    manager.install_a2a_hosted_policy(
        agent,
        resolver=agent.a2a_did_resolver,
        authorizer=agent.a2a_inbound_sender_authorizer,
        router=peer_router,
        requester=peer_requester,
    )
    native_publication = await prepare_hosted_native_publication(
        app, manager, name, agent, os.environ
    )
    if native_publication is not None:
        agent._native_a2a_publication = native_publication
    await _prepare_native_mcp(app, agent, name, manager=manager)
    _attach_stop_runtime(app, agent)
    _mount_feature_ui_assets(app, agents=(agent,))
    _mount_feature_routers(app, agents=(agent,))
    owned_route_ids.update(
        id(route) for route in app.routes if id(route) not in prior_route_ids
    )
    owned_feature_route_ids.update(
        id(route)
        for route in getattr(app.state, "_feature_routes", ())
        if id(route) not in prior_feature_route_ids
    )
    owned_router_keys.update(
        set(getattr(app.state, "_feature_router_keys", ())) - prior_router_keys
    )
    owned_feature_routes = [
        route
        for route in getattr(app.state, "_feature_routes", ())
        if id(route) in owned_feature_route_ids
    ]
    for key in owned_router_keys:
        owned_router_route_ids[key] = {
            id(route)
            for route in owned_feature_routes
            if isinstance(route, _LiveFeatureRoute)
            and route.lifecycle.registration_key == key
        }
    owned_ui_mount_ids.update(
        id(route)
        for route in getattr(app.state, "_feature_ui_mounts", ())
        if id(route) not in prior_ui_mount_ids
    )
    owned_ui_mount_paths.update(
        set(getattr(app.state, "_feature_ui_mount_paths", ()))
        - prior_ui_mount_paths
    )
    owned_ui_mounts = [
        route
        for route in getattr(app.state, "_feature_ui_mounts", ())
        if id(route) in owned_ui_mount_ids
    ]
    for mount_path in owned_ui_mount_paths:
        owned_ui_mount_route_ids[mount_path] = {
            id(route)
            for route in owned_ui_mounts
            if getattr(route, "path", None) == mount_path
        }
    owns_webhook_dispatch = (
        not prior_webhook_mounted
        and bool(
            getattr(app.state, "_feature_webhook_dispatch_mounted", False)
        )
    )

    # The host-level demo classification is a live fleet property.  Refresh it
    # on dynamic registration rather than leaving a cold-woken demo tenant
    # classified from the startup snapshot.
    from kestrel_sovereign.security.demo_isolation import classify_server_mode

    visible_after_commit = dict(manager.list_agents())
    visible_after_commit[name] = agent
    app.state.demo_mode = classify_server_mode(visible_after_commit)
    logger.info("Completed host onboarding for dynamically registered agent %r", name)
    return rollback_host_onboarding


def _host_config_mapping(config) -> dict:
    """Read-only host config mapping handed to host features via HostContext.

    Deliberately minimal: enough for a host feature to learn the host's
    bind/port and agent roster, plus only the operator-selected mappings under
    ``[host.features.<name>]``. This avoids coupling extensions to the full
    config object or exposing agent definitions and unrelated host settings.
    Carries only the tenant resolver (below) when no multi-agent config is
    available (e.g. a single-agent boot) — host features are host-scoped and
    must still mount. (Moved from the retired ``kestrel_sovereign.host`` — issue
    #2382.)

    Always injects the identity→tenant resolver (issue #2444) under
    ``observability_tenant_resolver`` — the seam the fleet observability host
    feature consumes in ``on_host_start`` to stamp each request's ``tenant_id``.
    It is present even on a single-agent boot (config ``None``) so the store is
    tenant-scoped regardless of deployment shape; zero-config resolves every
    request to one stable default personal tenant (INV-SOLO).
    """
    from copy import deepcopy

    from kestrel_sovereign.security.tenant_resolver import (
        HOST_CONFIG_KEY as _TENANT_RESOLVER_KEY,
    )
    from kestrel_sovereign.security.tenant_resolver import (
        build_tenant_resolver,
    )

    mapping: dict = {}
    if config is None:
        return {_TENANT_RESOLVER_KEY: build_tenant_resolver()}
    try:
        feature_config = getattr(config.host, "features", {})
        if isinstance(feature_config, dict):
            mapping.update(deepcopy(feature_config))
        mapping.update(
            {
                "host_bind": config.host.bind,
                "host_port": config.host.port,
                "agents": list(config.agents.keys()),
            }
        )
    except Exception:  # noqa: BLE001
        pass
    # Security-owned runtime values are written last. Besides the typed
    # HostConfig validator, this protects duck-typed/alternate config objects
    # from shadowing the identity→tenant resolver.
    mapping[_TENANT_RESOLVER_KEY] = build_tenant_resolver()
    return mapping


_SERVER_HOST_ENV = "KESTREL_SERVER_HOST"
_SERVER_PORT_ENV = "PORT"


def _apply_platform_host_port(config, env) -> None:
    """Keep host metadata aligned with the effective listen address.

    The packaged module CLI writes its resolved host and port to the environment
    before Uvicorn starts. Cloud Run and Azure Container Apps inject ``PORT``
    while their entrypoints pass the matching value to Uvicorn. Host features
    therefore receive the effective socket address through ``HostContext``
    rather than stale values from ``multi_agent.toml``.
    """
    runtime_host = env.get(_SERVER_HOST_ENV)
    if runtime_host is not None:
        config.host.bind = runtime_host

    platform_port = env.get(_SERVER_PORT_ENV)
    if platform_port is not None:
        config.host.port = int(platform_port)


# Total budget for Phoenix to become reachable after the host starts (#2589).
# The host is already serving by the time this runs; this only bounds how long
# the background task keeps (re)trying before it gives up and leaves /phoenix
# returning 503 until Phoenix recovers.
_PHOENIX_STARTUP_BUDGET_SECONDS = 180.0
# How often the background task re-checks ownership inside that budget.
_PHOENIX_STARTUP_POLL_SECONDS = 2.0


async def _start_phoenix_in_executor(app, supervisor) -> bool:
    """Run one Phoenix ``start`` call without losing its worker on cancellation.

    Cancelling ``asyncio.to_thread`` only cancels its awaiting coroutine; the
    executor worker can still launch the subprocess afterwards.  Keep the task
    on the app until it is terminal so shutdown can join the actual work before
    it calls ``supervisor.stop``.
    """
    start_task = asyncio.create_task(
        asyncio.to_thread(supervisor.start, wait_for_health=False),
        name="phoenix_supervisor_start",
    )
    app.state.phoenix_start_task = start_task
    try:
        return await asyncio.shield(start_task)
    finally:
        # On cancellation, the shield leaves the executor task running.  It is
        # then owned by ``_shutdown_phoenix``.  Only clear a terminal task; a
        # later restart never overwrites a still-running start operation.
        if (
            start_task.done()
            and getattr(app.state, "phoenix_start_task", None) is start_task
        ):
            app.state.phoenix_start_task = None


async def _start_phoenix_supervision(app) -> None:
    """Set up host-supervised Phoenix (#2570) and start it in the background.

    Runs in the host lifespan before agents start. The collision gate and the
    custody preflight run first. Nothing exports to this host's own collector
    (#4668, ruling rv-4668-1): an exporter holds a bare loopback URL, so
    another host that wins the port during this host's startup, or binds it
    after this host's child exits, would receive its spans, and nothing can
    recall an endpoint already copied into an agent. So an OTLP endpoint that
    names this host's Phoenix ports is withheld from this process before any
    tracer or agent reads it, whoever set it: older hosts set one
    automatically, and a restart carries it here. An endpoint naming another
    collector is the operator's and is kept. ``KESTREL_OTEL_PROJECT`` is
    still defaulted, since it names no destination. Fully degrades when
    arize-phoenix is not installed or ``KESTREL_PHOENIX_ENABLED=0``: the host
    is unaffected. A function of its own so this boundary can be tested
    without starting the rest of the lifespan.
    """
    app.state.phoenix = None
    app.state.phoenix_task = None
    # A Phoenix ``start`` call runs in an executor.  Its task is distinct from
    # the supervisor coroutine because cancelling the latter cannot stop an
    # already-running thread; shutdown joins this task before calling stop().
    app.state.phoenix_start_task = None
    # Reason tracing is off, surfaced on the authenticated /health/detailed so a
    # silent-off boot is visible to operators (#2690). ``None`` == not disabled.
    app.state.phoenix_disabled_reason = None
    # Before the try: if this cannot run, the host must not start with an
    # endpoint naming its own collector still in place.
    from kestrel_sovereign.phoenix_supervisor import withhold_own_collector_endpoint

    # The variables withheld, for /health/detailed; the helper logs them.
    app.state.phoenix_withheld_endpoint = withhold_own_collector_endpoint(
        os.environ
    )
    try:
        from kestrel_sovereign.phoenix_supervisor import (
            PhoenixStorageError,
            PhoenixSupervisor,
            autowire_otel_project,
            should_supervise_phoenix,
        )

        if should_supervise_phoenix():
            supervisor = PhoenixSupervisor()
            try:
                # Collision gate BEFORE prepare_storage (#2690): a configured
                # Phoenix port held by anything (this host has not spawned its
                # child yet), or a PID record naming a possible orphan,
                # disables tracing here, and nothing is signalled or migrated
                # out from under a live collector.
                stage = "its ports or PID record are not clear"
                await asyncio.to_thread(supervisor.reconcile_storage_conflict)
                # Privacy gate (#2609): establish/migrate private trace custody
                # before spawning the collector. A failure leaves
                # app.state.phoenix unset, so tracing is clearly disabled
                # rather than writing insecurely.
                stage = "private trace-store custody could not be established"
                await asyncio.to_thread(supervisor.prepare_storage)
            except PhoenixStorageError as exc:
                # Never a silent-off boot (#2690): log at ERROR once with a
                # clear operator action and record the reason for /health.
                # Labelled by the gate that refused, as start() labels it.
                reason = f"{stage}: {exc}"
                logger.error(
                    "Phoenix tracing DISABLED — %s. Operator action: resolve the "
                    "storage or port-ownership conflict reported above (confirm "
                    "what holds this host's Phoenix ports or store before "
                    "stopping anything, or give this host its own "
                    "KESTREL_PHOENIX_PORT and KESTREL_PHOENIX_GRPC_PORT, then "
                    "restart Kestrel); no traces are recorded until then.",
                    reason,
                )
                app.state.phoenix = None
                app.state.phoenix_disabled_reason = reason
            else:
                # Track the supervisor immediately so /phoenix + the mint can
                # gate on ownership (503 until this host's child holds both
                # of its ports).
                app.state.phoenix = supervisor
                # Group host + spawned-agent traces under a single Phoenix
                # project (obs#32) on whatever collector the operator chose.
                # Mutates os.environ so subprocess agents inherit it; the SDK's
                # tracing bootstrap (>= 0.30.2) reads KESTREL_OTEL_PROJECT.
                project = autowire_otel_project(os.environ)
                if project:
                    logger.info(
                        "KESTREL_OTEL_PROJECT auto-set to '%s' (fleet-scoped traces)",
                        project,
                    )
                logger.info(
                    "Phoenix is supervised, but nothing exports traces to it: "
                    "no exporter can be held to this host's own collector, so "
                    "an endpoint naming its ports is withheld (#4668). See "
                    "PHOENIX_TRACE_CUSTODY.md."
                )
                # Non-blocking first boot (#2589): Phoenix's first start (SQLite
                # schema creation) can exceed the launcher's health window. Bring
                # it up in the BACKGROUND (collision checks + retry) so the host's
                # own /health never waits on Phoenix; /phoenix returns 503 until
                # ready.
                app.state.phoenix_task = asyncio.create_task(
                    _supervise_phoenix_startup(app, supervisor)
                )
        else:
            from kestrel_sovereign.phoenix_supervisor import (
                _running_under_pytest,
                phoenix_available,
            )

            if _running_under_pytest():
                logger.info(
                    "Phoenix supervision suppressed under pytest (installed=%s) — "
                    "/phoenix returns 503.",
                    phoenix_available(),
                )
            else:
                logger.info(
                    "Phoenix trace backend disabled (installed=%s) — /phoenix returns 503.",
                    phoenix_available(),
                )
    except Exception as exc:  # noqa: BLE001 - Phoenix must never block startup
        # Never a silent-off boot (#2690): ERROR once with an operator action,
        # and surface the reason on /health/detailed.
        reason = f"supervision setup failed: {exc}"
        logger.error(
            "Phoenix tracing DISABLED — %s. Operator action: check the host logs "
            "above and restart Kestrel; no traces are recorded until then.",
            reason,
        )
        app.state.phoenix = None
        app.state.phoenix_disabled_reason = reason


async def _supervise_phoenix_startup(app, supervisor) -> None:
    """Bring Phoenix up in the background so host boot never blocks on it (#2589).

    Runs ``supervisor.start`` (collision checks + spawn) off the event loop,
    then polls reachability. It only re-invokes ``start`` if the child process
    died outright — a still-starting child (creating its SQLite schema on first
    boot) reports ``running`` and is left alone. Re-invocation is safe: a held
    port or a possible orphan makes ``start`` refuse rather than spawn a
    duplicate, and nothing is adopted or signalled.

    A terminal failure is NOT silent (#2690): when ``start`` returns ``False``
    (the supervisor keeps the specific cause in ``last_refusal``), when the
    retry budget expires without this host's child holding both of its
    ports, or on an unexpected error, this records
    ``app.state.phoenix_disabled_reason`` and logs one ERROR with an operator
    action. ``/health/detailed`` then surfaces the reason instead of
    ``disabled_reason: null``. The reason is cleared automatically once
    Phoenix becomes reachable (either here on a slow start, or by
    ``_phoenix_tracing_status`` when it checks ownership). The supervisor
    reference is left on ``app.state.phoenix`` so a slow child can still
    recover through ownership gating and shutdown can always reap it.
    """
    import asyncio
    import time as _time

    def _disable(reason: str, action: str) -> None:
        app.state.phoenix_disabled_reason = reason
        logger.error(
            "Phoenix tracing DISABLED — %s. Operator action: %s; no traces are "
            "recorded until then.",
            reason,
            action,
        )

    refused_action = (
        "confirm what holds this host's Phoenix ports or names its PID record "
        "before stopping anything; leave a live peer or an uncertain owner "
        "alone and give this host its own ports instead, then restart Kestrel"
    )
    try:
        # Initial collision checks + spawn, off the event loop (subprocess
        # launch + a short reachability probe).
        started = await _start_phoenix_in_executor(app, supervisor)
        if not started:
            _disable(
                f"supervised start refused: {supervisor.last_refusal}",
                refused_action,
            )
            return
        deadline = _time.monotonic() + _PHOENIX_STARTUP_BUDGET_SECONDS
        while _time.monotonic() < deadline:
            if await supervisor.is_reachable():
                logger.info("Phoenix trace backend is reachable.")
                # Recovered — clear any earlier transient disabled reason.
                app.state.phoenix_disabled_reason = None
                return
            if not supervisor.running:
                # The child exited before binding — try a fresh (re)start.
                logger.info("Phoenix child not running yet — restarting.")
                restarted = await _start_phoenix_in_executor(app, supervisor)
                if not restarted:
                    _disable(
                        f"supervised restart refused: {supervisor.last_refusal}",
                        refused_action,
                    )
                    return
            await asyncio.sleep(_PHOENIX_STARTUP_POLL_SECONDS)
        # The child never came to hold both of its ports. Name any holder the
        # listener table can see, so the reason says collision (or a split
        # bind) rather than a slow start; the budget alone proves neither.
        held = await asyncio.to_thread(supervisor.ports_held_by_another)
        if held:
            holders = "; ".join(
                f"port {port} by PID {', '.join(str(pid) for pid in pids)}"
                for port, pids in sorted(held.items())
            )
            _disable(
                f"another process holds this host's Phoenix ports ({holders}), "
                "and this host's child never held both of its ports within "
                f"{_PHOENIX_STARTUP_BUDGET_SECONDS:.0f}s",
                refused_action,
            )
            return
        _disable(
            "Phoenix did not become reachable within "
            f"{_PHOENIX_STARTUP_BUDGET_SECONDS:.0f}s",
            "inspect phoenix.log in the trace working directory, then restart "
            "Kestrel",
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - Phoenix must never crash the host
        _disable(
            f"background supervision error: {exc}",
            "check the host logs and restart Kestrel",
        )


async def _cancel_remote_work_past_deadline(
    agent: KestrelAgent, deadline: float, withdrawals: list[BaseException],
) -> bool:
    """Wait for the agent's retained cleanup until ``deadline``, then cancel
    the remote work it still waits on (#4028); True if withdrawn meanwhile.

    The single-agent counterpart of the fleet drain's budget: the caller
    then joins the same cleanup, so its local work is never abandoned.
    """
    from kestrel_sovereign._async_ownership import wait_owned_tasks_until
    from kestrel_sovereign.multi_agent.agent_manager import (
        cancel_remote_work_at_shutdown_budget,
    )

    pending = {owner for owner in agent_shutdown_completion_owners(agent) if not owner.done()}
    if not pending:
        return False
    observation = await wait_owned_tasks_until(pending, deadline=deadline)
    withdrawal = observation.cancellation
    if withdrawal is not None and all(withdrawal is not prior for prior in withdrawals):
        withdrawals.append(withdrawal)
    if any(not owner.done() for owner in pending):
        cancel_remote_work = getattr(agent, "cancel_retained_remote_work", None)
        cancelled = cancel_remote_work_at_shutdown_budget(
            cancel_remote_work if callable(cancel_remote_work) else None,
            "the agent",
        )
        logger.warning(
            "Host shutdown budget spent while the agent's shutdown was still "
            "running; cancelled its retained remote work (%s) and joining its "
            "local cleanup",
            "; ".join(cancelled) if cancelled else "none was running",
        )
    return withdrawal is not None


async def _shutdown_single_agent(
    agent: KestrelAgent, *, finite_errors: list[BaseException] | None = None,
    remote_work_deadline: float | None = None,
) -> bool | None:
    """Bound user-visible shutdown while retaining ownership of its tail.

    With ``remote_work_deadline`` every join of a retained tail, including
    one an earlier teardown left, waits only until then before the remote
    work it waits on is cancelled, as the fleet drain does.
    """
    cancelled = False
    failures, withdrawals = [], []
    # Failed initialization may already have handed native cleanup to the
    # Agent. Join that exact owner before a fresh shutdown can touch providers.
    if agent_shutdown_completion_owners(agent):
        if remote_work_deadline is not None:
            cancelled = await _cancel_remote_work_past_deadline(
                agent, remote_work_deadline, withdrawals,
            )
        try:
            cancelled = await await_agent_shutdown_completion(
                agent, withdrawals=withdrawals, finite_errors=failures,
            ) or cancelled
        except BaseException as error:
            failures.append(error)
    try:
        await asyncio.wait_for(agent.shutdown(), timeout=SHUTDOWN_TIMEOUT)
        logger.info("Agent shutdown complete.")
    except asyncio.TimeoutError:
        logger.warning(
            "Agent shutdown timed out (%ss); waiting for durable cleanup",
            SHUTDOWN_TIMEOUT,
        )
    except asyncio.CancelledError as error:
        cancelled = True
        failures.append(error)
        logger.debug("Agent shutdown cancelled")
    except BaseException as error:
        failures.append(error)
        logger.warning("Error during agent shutdown (%s)", type(error).__name__)
    if remote_work_deadline is not None:
        cancelled = await _cancel_remote_work_past_deadline(
            agent, remote_work_deadline, withdrawals,
        ) or cancelled
    cancelled = await await_agent_shutdown_completion(agent, withdrawals=withdrawals, finite_errors=failures) or cancelled
    if finite_errors is not None:
        finite_errors.extend(failures)
        finite_errors.extend(withdrawals)
        return not failures and not cancelled
    failure = execution_finite_error(*failures, *withdrawals)
    if failure is not None and (not isinstance(failure, asyncio.CancelledError) or is_execution_control_error(failure)):
        raise failure
    if cancelled:
        raise failure if isinstance(failure, asyncio.CancelledError) else withdrawals[-1] if withdrawals else asyncio.CancelledError()


def _attach_stop_runtime(app: FastAPI, agent) -> None:
    """Bind the host's Stop services to one agent before it accepts work.

    The distributed registry lets cooperative cancellation reach turns owned
    by other replicas; the receipt store and cleanup registry let the agent's
    ``a2a.peer_stop`` handler record every peer Stop durably (#3169).
    """

    from kestrel_sovereign.signals.sources.peer_stop import attach_stop_evidence
    from kestrel_sovereign.stop import StopCleanupRegistry

    distributed_stop = getattr(app.state, "distributed_invocation_registry", None)
    if distributed_stop is not None:
        distributed_stop.attach(agent)
    receipt_store = getattr(app.state, "stop_receipt_store", None)
    if receipt_store is None:
        return
    circuit = getattr(app.state, "peer_stop_circuit", None)
    if circuit is None:
        # Receipts without a circuit would honor peer Stops uncounted -- the
        # back door #3170 closes. The two open together or not at all.
        raise RuntimeError("peer Stop circuit breaker is not initialized")
    cleanup_registry = getattr(app.state, "stop_cleanup_registry", None)
    if cleanup_registry is None:
        cleanup_registry = StopCleanupRegistry()
        app.state.stop_cleanup_registry = cleanup_registry
    attach_stop_evidence(
        agent,
        receipt_store=receipt_store,
        cleanup_registry=cleanup_registry,
        circuit=circuit,
    )


async def _initialize_stop_receipts(app: FastAPI) -> None:
    """Open the host-owned evidence store before any agent can accept work."""

    app.state.stop_receipt_store = None
    app.state.stop_receipt_db = None
    app.state.stop_receipt_store_error = ""
    app.state.peer_stop_circuit = None
    app.state.distributed_invocation_registry = None
    db = None
    invocation_store = None
    distributed_stop = None
    try:
        from kestrel_sovereign.host_features.storage import (
            prepare_host_database,
            validate_sqlite_family_private,
        )
        from kestrel_sovereign.signals.sources.peer_stop import (
            resolve_peer_stop_circuit_policy,
        )
        from kestrel_sovereign.stop import (
            DistributedInvocationRegistry,
            PeerStopCircuitStore,
            StopReceiptStore,
        )
        from kestrel_sovereign.stop.invocation import (
            open_distributed_invocation_store,
        )
        from kestrel_sovereign.storage.async_database import AsyncDatabase

        backend = os.environ.get("KESTREL_DB_BACKEND", "sqlite").lower()
        if backend == "postgres":
            dsn = os.environ.get("KESTREL_DATABASE_URL")
            if not dsn:
                raise RuntimeError(
                    "PostgreSQL Stop receipt storage requires KESTREL_DATABASE_URL"
                )
            db = await AsyncDatabase.create(
                {
                    "backend": "postgres",
                    "dsn": dsn,
                    "min_pool_size": STOP_RECEIPT_POSTGRES_POOL_SIZE,
                    "max_pool_size": STOP_RECEIPT_POSTGRES_POOL_SIZE,
                }
            )
        else:
            path = prepare_host_database()
            db = await AsyncDatabase.sqlite(str(path))
            validate_sqlite_family_private(path)
        store = StopReceiptStore(db)
        await store.ensure_schema()
        circuit = PeerStopCircuitStore(
            db, policy=resolve_peer_stop_circuit_policy()
        )
        await circuit.ensure_schema()
        # On SQLite the owner lease is alone in its own file beside the host
        # database (#4280); the registry's close closes it.
        invocation_store = await open_distributed_invocation_store(db)
        await invocation_store.ensure_schema()
        distributed_stop = DistributedInvocationRegistry(invocation_store)
        distributed_stop.start()
        app.state.stop_receipt_db = db
        app.state.stop_receipt_store = store
        app.state.peer_stop_circuit = circuit
        app.state.distributed_invocation_registry = distributed_stop
    except BaseException as error:
        cleanup_cancelled = isinstance(error, asyncio.CancelledError)
        cleanup_failures: list[BaseException] = []
        withdrawals = []
        if distributed_stop is not None:
            close_registry = asyncio.create_task(
                distributed_stop.close(),
                name="stop_receipts_startup:close_registry",
            )
            cancelled, failure = await await_lifecycle_task_completion(
                close_registry, withdrawals=withdrawals,
            )
            cleanup_cancelled = cleanup_cancelled or cancelled
            if failure is not None:
                cleanup_failures.append(failure)
        if invocation_store is not None:
            # A no-op once the registry's close has closed it.
            close_lease = asyncio.create_task(
                invocation_store.close_lease_database(),
                name="stop_receipts_startup:close_lease_database",
            )
            cancelled, failure = await await_lifecycle_task_completion(
                close_lease, withdrawals=withdrawals,
            )
            cleanup_cancelled = cleanup_cancelled or cancelled
            if failure is not None:
                cleanup_failures.append(failure)
        if db is not None:
            close_db = asyncio.create_task(
                db.close(),
                name="stop_receipts_startup:close_database",
            )
            cancelled, failure = await await_lifecycle_task_completion(close_db, withdrawals=withdrawals)
            cleanup_cancelled = cleanup_cancelled or cancelled
            if failure is not None:
                cleanup_failures.append(failure)
        app.state.stop_receipt_store_error = type(error).__name__
        for failure in cleanup_failures:
            error.add_note(
                "Durable Stop startup cleanup also failed: "
                f"{type(failure).__name__}: {failure}"
            )
        terminal = execution_finite_error(error, *cleanup_failures, *withdrawals)
        if terminal is not None and is_execution_control_error(terminal):
            raise terminal
        if not isinstance(error, (Exception, asyncio.CancelledError)):
            raise
        if cleanup_cancelled:
            cancellation = (
                error
                if isinstance(error, asyncio.CancelledError)
                else asyncio.CancelledError()
            )
            if cancellation is not error:
                cancellation.add_note(
                    "Durable Stop startup failed before cancellation: "
                    f"{type(error).__name__}: {error}"
                )
            raise cancellation
        logger.error(
            "Durable Stop receipt storage failed to initialize (%s); "
            "the host will not become ready",
            type(error).__name__,
            exc_info=True,
        )
        raise RuntimeError(
            "Durable Stop evidence failed to initialize"
        ) from error


async def _shutdown_stop_receipts(app: FastAPI) -> None:
    # Keep this primitive safe for focused tests and recovery callers that do
    # not drive the full ordered server teardown.
    registry = getattr(app.state, "distributed_invocation_registry", None)
    if registry is not None:
        await registry.close()
        if getattr(app.state, "distributed_invocation_registry", None) is registry:
            app.state.distributed_invocation_registry = None
    db = getattr(app.state, "stop_receipt_db", None)
    # Teardown retires a failed startup too. Left behind, its error would make
    # an app reused without its lifespan answer 503 for a failure that belongs
    # to a lifespan already gone (#3286).
    app.state.stop_receipt_store_error = ""
    app.state.stop_receipt_store = None
    app.state.peer_stop_circuit = None
    if db is not None:
        await db.close()
        if getattr(app.state, "stop_receipt_db", None) is db:
            app.state.stop_receipt_db = None


async def _shutdown_distributed_invocations(app: FastAPI) -> None:
    """Retire this process's ownership rows after agents finish cleanup."""

    registry = getattr(app.state, "distributed_invocation_registry", None)
    if registry is not None:
        await registry.close()
        if getattr(app.state, "distributed_invocation_registry", None) is registry:
            app.state.distributed_invocation_registry = None


async def _shutdown_stop_cleanup(app: FastAPI) -> None:
    """Drain application-owned Stop tails before their agents are released."""

    from kestrel_sovereign.stop import StopCleanupRegistry

    registry = getattr(app.state, "stop_cleanup_registry", None)
    if registry is None:
        return
    if not isinstance(registry, StopCleanupRegistry):
        raise TypeError("app Stop cleanup registry has an invalid type")
    await registry.drain()
    if getattr(app.state, "stop_cleanup_registry", None) is registry:
        app.state.stop_cleanup_registry = None


async def _shutdown_phoenix(app: FastAPI, *, withdrawals=None, finite_errors=None) -> bool:
    """Release all server-owned Phoenix work before lifespan teardown returns.

    The supervisor task and its proxy client are server-owned resources.  A
    cancelled agent shutdown must not strand either one: join the task and the
    async close despite repeated cancellation, then always terminate the child
    even when closing the proxy client fails.  The return value lets the caller
    re-raise cancellation only after this teardown is complete.
    """
    cancelled = False
    failures = []
    withdrawals = [] if withdrawals is None else withdrawals
    join_originals = [] if finite_errors is None else finite_errors

    async def observe_original(task, label):
        nonlocal cancelled
        try:
            join_cancelled, failure = await await_lifecycle_task_completion(
                task, withdrawals=withdrawals,
            )
        except BaseException as error:
            join_cancelled, failure = False, error
        cancelled = cancelled or join_cancelled
        if failure is not None:
            join_originals.append(failure)
            if (is_execution_control_error(failure)
                    or not isinstance(failure, (Exception, asyncio.CancelledError))):
                failures.append(failure)
            if not isinstance(failure, asyncio.CancelledError):
                logger.warning(
                    "Phoenix %s failed during shutdown: %s", label, failure,
                    exc_info=(type(failure), failure, failure.__traceback__),
                )

    phoenix_task = getattr(app.state, "phoenix_task", None)
    if phoenix_task is not None:
        if not phoenix_task.done():
            phoenix_task.cancel()
        await observe_original(phoenix_task, "supervision task")
        if phoenix_task.done():
            app.state.phoenix_task = None

    # ``phoenix_task`` can finish immediately when it is cancelled while its
    # shielded executor-backed ``start`` is still running.  Never cancel this
    # task: cancelling it would still leave the worker thread alive.  Join it
    # first, then stop the supervisor so a late worker cannot launch Phoenix
    # after teardown has returned.
    phoenix_start_task = getattr(app.state, "phoenix_start_task", None)
    if phoenix_start_task is not None:
        await observe_original(phoenix_start_task, "startup worker")
        if phoenix_start_task.done() and getattr(app.state, "phoenix_start_task", None) is phoenix_start_task:
            app.state.phoenix_start_task = None

    phoenix = getattr(app.state, "phoenix", None)
    if phoenix is None:
        terminal = execution_observation_error(*failures, *join_originals, *withdrawals) if failures else None
        if terminal is not None:
            raise terminal
        return cancelled

    from kestrel_sovereign._async_ownership import (
        OwnedTaskAdmission,
        await_owned_task,
        create_owned_task,
        owned_task_admission_error,
        owned_task_error,
    )
    from kestrel_sovereign.execution_custody import bind_execution_cleanup, execution_native_source_error

    close_task = getattr(app.state, "phoenix_proxy_close_task", None)
    close_failure = getattr(app.state, "phoenix_proxy_close_error", None)
    resource = getattr(app.state, "phoenix_proxy_close_resource", None)
    previous_supervisor = getattr(app.state, "phoenix_proxy_close_supervisor", None)
    stop_failure = None
    try:
        if (close_task is not None or close_failure is not None) and previous_supervisor is not phoenix:
            mismatch = _unstarted_lifespan_phase_error(
                RuntimeError("previous Phoenix supervisor must retire before replacement"),
                tuple(original for original in (previous_supervisor or resource, phoenix) if original is not None),
            )
            close_failure = execution_finite_error(
                close_failure, mismatch, retain_originals=True, isolate_control_originals=True,
            )
            raise close_failure
        if close_task is None and close_failure is None:
            app.state.phoenix_proxy_close_supervisor = phoenix
            resource = getattr(phoenix, "_client", None)
            if resource is None:
                resource = phoenix
            app.state.phoenix_proxy_close_resource = resource
            admission = OwnedTaskAdmission()
            try:
                with bind_execution_cleanup(phoenix):
                    close_task = create_owned_task(
                        phoenix.aclose(), name="server_phoenix:original_proxy_close",
                        retain_originals=True, retirement_resource=resource,
                        admission=admission,
                    )
                app.state.phoenix_proxy_close_task = close_task
            except BaseException as error:
                close_task = admission.task
                app.state.phoenix_proxy_close_task = close_task
                close_failure = owned_task_admission_error(resource, admission, error)
        if close_task is not None:
            outcome = await await_owned_task(close_task)
            cancelled = cancelled or outcome.cancellation is not None
            if outcome.cancellation is not None:
                withdrawals.append(outcome.cancellation)
            if outcome.error is not None:
                failures.append(outcome.error)
            physical = owned_task_error(close_task)
            close_failure = execution_finite_error(
                close_failure, execution_native_source_error(physical) or physical,
                retain_originals=True,
                isolate_control_originals=True,
            )
        if close_failure is not None:
            from kestrel_sovereign.execution_custody import execution_cleanup_debts
            if not any(value is resource and owner is close_task
                       for value, owner in execution_cleanup_debts(close_failure)):
                debt = RuntimeError("original Phoenix proxy retirement failed")
                debt.__cause__ = execution_native_source_error(close_failure) or close_failure
                debt._kestrel_native_retirement_debts = ((resource, close_task),)
                close_failure = execution_finite_error(
                    close_failure, debt, retain_originals=True, isolate_control_originals=True,
                )
            app.state.phoenix_proxy_close_error = close_failure
            failures.append(close_failure)
    finally:
        try:
            phoenix.stop()
        except BaseException as error:
            # stop() runs synchronously in this ORIGINAL owner, so this Task
            # (not an unaccepted replacement) witnessed the failed retirement.
            debt = RuntimeError("original Phoenix process stop failed")
            debt.__cause__ = execution_native_source_error(error) or error
            debt._kestrel_native_retirement_debts = ((phoenix, asyncio.current_task()),)
            stop_failure = execution_finite_error(
                error, debt, retain_originals=True, isolate_control_originals=True,
            )
            failures.append(stop_failure)
        if close_failure is None and stop_failure is None:
            app.state.phoenix = None
            app.state.phoenix_proxy_close_task = None
            app.state.phoenix_proxy_close_resource = None
            app.state.phoenix_proxy_close_supervisor = None

    terminal = execution_observation_error(*failures, *join_originals, *withdrawals) if failures else None
    if terminal is not None:
        raise terminal
    return cancelled


def _bind_host_services(app: FastAPI, resolver, *, retiring=False) -> None:
    """Publish/retire exact host discovery through public agent lifecycle seams."""
    manager = getattr(app.state, "agent_manager", None)
    target = manager if manager is not None else getattr(app.state, "agent", None)
    if target is None:
        return
    if retiring:
        clear = getattr(target, "clear_host_service_resolver", None)
        if callable(clear):
            clear(resolver)
    else:
        bind = getattr(target, "bind_host_service_resolver", None)
        if callable(bind):
            bind(resolver)


async def _shutdown_host_features(app: FastAPI) -> None:
    """Release host-scoped resources without leaving later resources behind."""
    from kestrel_sovereign import host_features as _hf

    host_features = getattr(app.state, "host_features", []) or []
    host_context = getattr(app.state, "host_context", None)
    failures = []
    try:
        _bind_host_services(app, getattr(host_context, "operator_registry", None), retiring=True)
    except BaseException as error:
        failures.append(error)
    try:
        if host_features and host_context is not None:
            await _hf.stop_host_features(host_features, host_context)
    except BaseException as exc:
        logger.warning("Host feature shutdown failed: %s", exc)
        if not isinstance(exc, Exception) or is_execution_control_error(exc):
            failures.append(exc)
    # Do not let either the stop catch or a later independent unmount/context
    # close replace the original native receipt. Each original cleanup still
    # runs, and its own failure is propagated only after the entire drain.
    for unmount in (_hf.unmount_host_features, _unmount_feature_routers, _unmount_feature_ui_assets):
        try:
            unmount(app)
        except BaseException as exc:
            failures.append(exc)
    if host_context is not None:
        try:
            await _hf.close_host_context(host_context)
        except BaseException as exc:
            failures.append(exc)
    failure = execution_observation_error(*failures)
    if failure is not None:
        raise failure
    if getattr(app.state, "host_context", None) is host_context:
        app.state.host_context = None
    if getattr(app.state, "host_features", None) is host_features:
        app.state.host_features = []


_SHARED_AGENT_POSTGRES_MAX_POOL_SIZE_ENV = (
    "KESTREL_SHARED_AGENT_POSTGRES_MAX_POOL_SIZE"
)
_SHARED_AGENT_POSTGRES_ADVISORY_MAX_POOL_SIZE_ENV = (
    "KESTREL_SHARED_AGENT_POSTGRES_ADVISORY_MAX_POOL_SIZE"
)
_DEFAULT_SHARED_AGENT_POSTGRES_MAX_POOL_SIZE = 20
_DEFAULT_SHARED_AGENT_POSTGRES_ADVISORY_MAX_POOL_SIZE = 4


def _load_positive_int_env(name: str, default: int) -> int:
    """Load a positive host-capacity setting, failing startup on bad input."""

    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _uses_shared_postgres_scheduler() -> bool:
    """Whether this host can safely poll the fleet's shared schedule table."""
    return (
        os.environ.get("KESTREL_DB_BACKEND", "sqlite").lower() == "postgres"
        and bool(os.environ.get("KESTREL_DATABASE_URL"))
    )


async def _start_shared_agent_postgres_backend(app: FastAPI):
    """Create the host-owned pools shared by every local PostgreSQL agent."""

    app.state.shared_agent_postgres_backend = None
    if not _uses_shared_postgres_scheduler():
        return None
    from kestrel_sovereign.storage.db.postgres import PostgresBackend

    # These pools are fleet-wide, not the old per-agent pools. Keep explicit,
    # independent operator budgets for ordinary database work and for the much
    # rarer session-advisory operations. Scheduler effect gates use the host
    # scheduler's own storage backend, so its concurrency is deliberately not
    # used to size either pool here.
    operational_capacity = _load_positive_int_env(
        _SHARED_AGENT_POSTGRES_MAX_POOL_SIZE_ENV,
        _DEFAULT_SHARED_AGENT_POSTGRES_MAX_POOL_SIZE,
    )
    advisory_capacity = _load_positive_int_env(
        _SHARED_AGENT_POSTGRES_ADVISORY_MAX_POOL_SIZE_ENV,
        _DEFAULT_SHARED_AGENT_POSTGRES_ADVISORY_MAX_POOL_SIZE,
    )
    backend = PostgresBackend(
        dsn=os.environ["KESTREL_DATABASE_URL"],
        min_pool_size=min(2, operational_capacity),
        max_pool_size=operational_capacity,
        advisory_max_pool_size=advisory_capacity,
    )
    app.state.shared_agent_postgres_backend = backend
    try:
        await backend.connect()
    except BaseException as startup_failure:
        cleanup_cancelled, cleanup_failure, _, cleanup_withdrawal = await _run_lifespan_shutdown_phase(
            "shared_agent_postgres_startup_cleanup", backend.close,
            resources=(backend,),
        )
        if cleanup_failure is None:
            app.state.shared_agent_postgres_backend = None
        else:
            startup_failure.add_note(
                "Shared PostgreSQL startup cleanup also failed: "
                f"{type(cleanup_failure).__name__}"
            )
        terminal = execution_finite_error(startup_failure, cleanup_failure, cleanup_withdrawal,
                                           retain_originals=True, isolate_control_originals=True)
        if terminal is not None and is_execution_control_error(terminal):
            raise terminal
        if cleanup_cancelled and not isinstance(
            startup_failure, asyncio.CancelledError
        ):
            raise asyncio.CancelledError() from startup_failure
        raise
    return backend


async def _shutdown_shared_agent_postgres_backend(app: FastAPI) -> None:
    """Close host-owned pools only after every child has terminally drained."""

    backend = getattr(app.state, "shared_agent_postgres_backend", None)
    if backend is None:
        return
    if (
        getattr(app.state, "agent_manager", None) is not None
        or getattr(app.state, "startup_cleanup_agent_manager", None) is not None
        or getattr(app.state, "startup_cleanup_agent", None) is not None
        or getattr(app.state, "unpublished_llm_owners", None)
    ):
        raise RuntimeError(
            "refusing to close shared PostgreSQL pools while an agent manager "
            "still owns children"
        )
    await backend.close()
    app.state.shared_agent_postgres_backend = None


async def _prepare_shared_postgres_scheduler_protocol(app: FastAPI, manager, config) -> None:
    """Seed one shared scheduler protocol epoch before agent runners start.

    Hosted ``SchedulerFeature`` instances do not create agent-scoped polling
    runners, but their post-load hooks still seed defaults concurrently. Do one
    non-polling host bootstrap first: discover every configured local DID
    without initializing it, establish the database-global provenance marker,
    and write every DID's rollout row in the same protocol pass.

    This deliberately closes its temporary storage before agent initialization.
    It is a migration/preflight owner, not a second scheduler replica; starting
    a polling host runner here could race a concurrent autostart cold load.
    ``_start_host_scheduler`` creates the long-lived executor only after the
    configured fleet has completed its initialization phase.
    """
    if not _uses_shared_postgres_scheduler():
        return

    # Mark every subsequently loaded AgentManager tenant before feature
    # initialization. The long-lived host runner below is the sole poller and
    # owns the manager's live authority/lifecycle gates; an agent-scoped runner
    # would retain stale execution authority across remove_agent().
    configure_host_polling = getattr(
        manager, "set_scheduler_polling_managed_by_host", None
    )
    if callable(configure_host_polling):
        configure_host_polling(True)

    from kestrel_sovereign.features.scheduler.feature import SchedulerFeature
    from kestrel_sovereign.features.scheduler.runner import (
        AgentManagerHostedSchedulerExecutor,
        SchedulerRunner,
    )
    from kestrel_sovereign.storage.async_storage import AsyncStorage

    # Do this before ``load_from_config``.  The manager's lookup is explicitly
    # read-only and omits an unincepted/unresolved DID rather than creating a
    # blank identity DB or withholding healthy peers from the shared fleet.
    agent_configs = await manager.local_agent_configs_by_did(config)
    for name, error in getattr(manager, "cold_scheduler_identity_failures", ()):
        _latch_scheduler_readiness_failure(
            app,
            "identity",
            error,
            agent_name=name,
        )
    if not agent_configs:
        logger.info("Shared scheduler protocol bootstrap skipped: no local agents")
        return

    storage = AsyncStorage(
        backend="postgres",
        dsn=os.environ["KESTREL_DATABASE_URL"],
    )
    preflight_failure: BaseException | None = None
    try:
        await storage.initialize()
        if storage.db is None:
            raise RuntimeError(
                "shared PostgreSQL scheduler protocol storage did not initialize"
            )

        def _on_scheduler_protocol_failure(error: BaseException) -> None:
            _latch_scheduler_readiness_failure(app, "protocol", error)

        live_authority = getattr(manager, "is_scheduler_agent_authorized", None)
        live_scope = getattr(manager, "scheduler_authorized_agent_ids", None)
        runner = SchedulerRunner(
            db=storage.db,
            agent_id=None,
            executor=AgentManagerHostedSchedulerExecutor(manager, agent_configs),
            authorized_agent_ids=agent_configs.keys(),
            authorized_agent_ids_provider=(
                live_scope if callable(live_scope) else None
            ),
            is_agent_authorized=(
                live_authority if callable(live_authority) else None
            ),
            on_protocol_failure=_on_scheduler_protocol_failure,
            misfire_grace_seconds=SchedulerFeature._load_misfire_grace_seconds(),
            max_concurrent_tasks=SchedulerFeature._load_max_concurrent_tasks(),
            lease_seconds=SchedulerFeature._load_lease_seconds(),
        )
        # This is intentionally ``_ensure_tables`` rather than ``start``.  It
        # establishes the durable schema/provenance/rollout state but never
        # polls or dispatches while autostart agents are being initialized.
        await runner._ensure_tables()
    except BaseException as error:
        preflight_failure = error
        if not isinstance(error, asyncio.CancelledError):
            _latch_scheduler_readiness_failure(app, "protocol", error)
        raise
    finally:
        # A transient bootstrap pool is invisible to ordinary server teardown,
        # so this helper remains its cancellation-safe lifecycle owner until it
        # is terminal.  Do not allow a repeated cancellation to strand it.
        close_cancelled, close_failure, _, close_withdrawal = await _run_lifespan_shutdown_phase(
            "host_scheduler_protocol_preflight_close", storage.close,
            resources=(storage,),
        )
        terminal = execution_finite_error(preflight_failure, close_failure, close_withdrawal,
                                           retain_originals=True, isolate_control_originals=True)
        if terminal is not None and is_execution_control_error(terminal):
            raise terminal
        if close_failure is not None:
            if not isinstance(close_failure, asyncio.CancelledError):
                logger.warning(
                    "Shared scheduler protocol preflight storage close failed: %s",
                    close_failure,
                    exc_info=(
                        type(close_failure),
                        close_failure,
                        close_failure.__traceback__,
                    ),
                )
            if preflight_failure is None:
                if not isinstance(close_failure, asyncio.CancelledError):
                    _latch_scheduler_readiness_failure(
                        app, "protocol", close_failure
                    )
                raise close_failure
        if close_cancelled and preflight_failure is None:
            raise asyncio.CancelledError()


async def _start_host_scheduler(app: FastAPI, manager, config) -> None:
    """Start the shared-PostgreSQL scheduler that can wake cold local agents.

    Agent-scoped runners remain the standalone executor implementation outside
    this topology. In a shared PostgreSQL fleet, this is the sole poller: it
    claims rows without an ``agent_id`` scope and dispatches through
    ``AgentManager``; therefore an occurrence for ``autostart=false`` can load
    its target only after the claim succeeds. The dedicated storage connection
    belongs to the host lifecycle, not to any agent that the scheduler might
    wake or later shut down.
    """
    app.state.host_scheduler_runner = None
    app.state.host_scheduler_storage = None
    app.state.scheduler_cold_agent_failures = []
    # The schema-only preflight runs before parallel agent initialization and
    # may already have latched an unresolved DID or protocol failure.  A later
    # transition into the long-lived host runner must not make that safety
    # evidence disappear from readiness.
    if not hasattr(app.state, "scheduler_readiness_failures"):
        app.state.scheduler_readiness_failures = []
    if not _uses_shared_postgres_scheduler():
        return

    from kestrel_sovereign.features.scheduler.feature import SchedulerFeature
    from kestrel_sovereign.features.scheduler.runner import (
        AgentManagerHostedSchedulerExecutor,
        SchedulerRunner,
    )
    from kestrel_sovereign.storage.async_storage import AsyncStorage

    # Build this before the first poll and from *all* local configuration,
    # including cold (autostart=false) agents.  The manager resolves cold DIDs
    # from their local identity store without loading the agent itself.
    agent_configs = await manager.local_agent_configs_by_did(config)
    cold_identity_failures = getattr(
        manager, "cold_scheduler_identity_failures", []
    )
    for name, error in cold_identity_failures:
        _latch_scheduler_readiness_failure(
            app,
            "identity",
            error,
            agent_name=name,
        )
    # Kept as a named compatibility field for authenticated diagnostics; its
    # entries are the same redacted readiness records, never exception text.
    app.state.scheduler_cold_agent_failures = list(
        getattr(app.state, "scheduler_readiness_failures", ())
    )
    for failure in app.state.scheduler_cold_agent_failures:
        logger.error(
            "Shared scheduler cannot wake configured agent %r (cause=%s)",
            failure.get("agent"),
            failure["cause_type"],
        )
    storage = AsyncStorage(
        backend="postgres",
        dsn=os.environ["KESTREL_DATABASE_URL"],
    )
    # Publish ownership before the first await.  A cancellation or initialization
    # failure can then use the ordinary host teardown path to close this
    # connection rather than leaving an invisible pool behind.
    app.state.host_scheduler_storage = storage
    runner = None
    try:
        await storage.initialize()
        if storage.db is None:
            raise RuntimeError("shared PostgreSQL scheduler storage did not initialize")
        def _on_scheduler_protocol_failure(error: BaseException) -> None:
            _latch_scheduler_readiness_failure(app, "protocol", error)

        live_authority = getattr(manager, "is_scheduler_agent_authorized", None)
        live_scope = getattr(manager, "scheduler_authorized_agent_ids", None)
        runner = SchedulerRunner(
            db=storage.db,
            agent_id=None,
            executor=AgentManagerHostedSchedulerExecutor(manager, agent_configs),
            authorized_agent_ids=agent_configs.keys(),
            authorized_agent_ids_provider=(
                live_scope if callable(live_scope) else None
            ),
            is_agent_authorized=(
                live_authority if callable(live_authority) else None
            ),
            on_protocol_failure=_on_scheduler_protocol_failure,
            misfire_grace_seconds=SchedulerFeature._load_misfire_grace_seconds(),
            max_concurrent_tasks=SchedulerFeature._load_max_concurrent_tasks(),
            lease_seconds=SchedulerFeature._load_lease_seconds(),
            failure_alert_threshold=(
                SchedulerFeature._load_failure_alert_threshold()
            ),
        )
        # ``runner.start`` runs schema migration / rollout fencing and can fail.
        # Publish it first so cleanup also reaches a partially-started runner.
        app.state.host_scheduler_runner = runner
        await runner.start()

        async def _register_runtime_scheduler_tenant(
            name: str,
            agent_id: str,
            _config,
        ):
            # The manager has already published live config authority, but has
            # not yet exposed this DID to the host runner's execution scope.
            # Prepare its rollout row under the same database-global bootstrap
            # serialization as process startup, before SchedulerFeature
            # post-load can seed built-ins.
            tenant_runner = SchedulerRunner(
                db=storage.db,
                agent_id=None,
                executor=AgentManagerHostedSchedulerExecutor(manager),
                authorized_agent_ids=(agent_id,),
                on_protocol_failure=_on_scheduler_protocol_failure,
                misfire_grace_seconds=(
                    SchedulerFeature._load_misfire_grace_seconds()
                ),
                max_concurrent_tasks=(
                    SchedulerFeature._load_max_concurrent_tasks()
                ),
                lease_seconds=SchedulerFeature._load_lease_seconds(),
            )
            registration = await tenant_runner.prepare_tenant_registration()

            async def _rollback_runtime_scheduler_tenant() -> None:
                await tenant_runner.rollback_tenant_registration(registration)

            # The manager retains this callable only until app-owned
            # onboarding commits. Carry the private nonce through that seam so
            # SchedulerFeature can stamp schedules seeded during the pending
            # registration and rollback can identify only those rows.
            _rollback_runtime_scheduler_tenant.scheduler_registration_nonce = (
                registration.registration_nonce
            )

            logger.info(
                "Prepared shared scheduler protocol for runtime agent %r",
                name,
            )
            return _rollback_runtime_scheduler_tenant

        configure_registration = getattr(
            manager, "set_scheduler_tenant_registration_hook", None
        )
        if callable(configure_registration):
            configure_registration(_register_runtime_scheduler_tenant)
    except BaseException as startup_failure:
        cleanup_cancelled, cleanup_failure, _, cleanup_withdrawal = await _run_lifespan_shutdown_phase(
            "host_scheduler_startup_cleanup", lambda: _shutdown_host_scheduler(app),
            resources=tuple(owner for owner in (storage, runner) if owner is not None),
        )
        if cleanup_failure is not None and not isinstance(
            cleanup_failure, asyncio.CancelledError
        ):
            logger.warning(
                "Host scheduler startup cleanup failed after %s: %s",
                type(startup_failure).__name__,
                cleanup_failure,
                exc_info=(
                    type(cleanup_failure),
                    cleanup_failure,
                    cleanup_failure.__traceback__,
                ),
            )
        terminal = execution_finite_error(startup_failure, cleanup_failure, cleanup_withdrawal,
                                           retain_originals=True, isolate_control_originals=True)
        if terminal is not None and is_execution_control_error(terminal):
            raise terminal
        if cleanup_cancelled and not isinstance(
            startup_failure, asyncio.CancelledError
        ):
            raise asyncio.CancelledError() from startup_failure
        raise

    logger.info(
        "Started shared PostgreSQL scheduler for %d local agent(s)",
        len(agent_configs),
    )


async def _shutdown_host_scheduler(app: FastAPI) -> None:
    """Stop the host-owned scheduler before agent storage is released."""
    runner = getattr(app.state, "host_scheduler_runner", None)
    storage = getattr(app.state, "host_scheduler_storage", None)
    manager = getattr(app.state, "agent_manager", None)
    failures = []
    if manager is not None:
        configure_registration = getattr(
            manager, "set_scheduler_tenant_registration_hook", None
        )
        if callable(configure_registration):
            try:
                configure_registration(None)
            except BaseException as error:
                failures.append(error)
    # The runner's stop owns physical joins. Attempt storage retirement too,
    # but neither a later close failure nor state cleanup may erase its exact
    # native receipt or a failed original owner's strong application reference.
    for attribute, resource, method in (
        ("host_scheduler_runner", runner, "stop"),
        ("host_scheduler_storage", storage, "close"),
    ):
        if resource is None:
            continue
        try:
            await getattr(resource, method)()
        except BaseException as error:
            failures.append(error)
        else:
            if getattr(app.state, attribute, None) is resource:
                setattr(app.state, attribute, None)
    terminal = execution_observation_error(*failures)
    if terminal is not None:
        raise terminal


async def _shutdown_server_agents(
    app: FastAPI, *, remote_work_deadline: float | None = None,
) -> None:
    """Run the agent-owned shutdown phase for either server topology.

    ``remote_work_deadline`` is the loop time, taken from the host shutdown
    budget, past which the remote work a stopping agent still waits on is
    cancelled: by a fleet's terminal drain for a quarantined agent, and by
    ``_shutdown_single_agent`` for a standalone one (#4028).
    """
    manager = getattr(app.state, "agent_manager", None)
    cleanup_manager = getattr(app.state, "startup_cleanup_agent_manager", None)
    managers = []
    for candidate in (manager, cleanup_manager):
        if candidate is not None and all(candidate is not known for known in managers):
            managers.append(candidate)
    failures = []
    for owned_manager in managers:
        try:
            arm_remote_work_deadline = getattr(
                owned_manager, "arm_shutdown_remote_work_deadline", None
            )
            if callable(arm_remote_work_deadline):
                arm_remote_work_deadline(remote_work_deadline)
            await owned_manager.shutdown_all()
            _report_not_yet_released(owned_manager)
            _retain_releasing_agent_manager(app, owned_manager)
        except BaseException as error:
            failures.append(error)
    if managers and not failures:
        logger.info("All agents shutdown complete.")
    owned_agents = []
    for attribute in ("agent", "startup_cleanup_agent"):
        agent = getattr(app.state, attribute, None)
        if agent is not None and all(agent is not known for known in owned_agents):
            owned_agents.append(agent)
            try:
                completed = await _shutdown_single_agent(
                    agent, finite_errors=failures,
                    remote_work_deadline=remote_work_deadline,
                )
            except BaseException as error:
                failures.append(error)
            else:
                if completed and getattr(app.state, attribute, None) is agent:
                    _retain_standalone_agent_storage(app, attribute, agent)
                    _retain_standalone_spawn_manager(app, agent)
                    setattr(app.state, attribute, None)
    terminal = execution_observation_error(*failures)
    if terminal is not None:
        raise terminal


def _report_not_yet_released(*owners) -> None:
    """Log, by reason, what a stopping process has not released (#4328).

    ``owners`` are agent managers or release gates. A held release or a
    stopped agent's storage that has not let go is reported, never raised:
    the process still exits cleanly.
    """
    summary = not_yet_released_summary(release_reports(*owners))
    if summary is not None:
        logger.warning(summary)


def _retain_releasing_agent_manager(app: FastAPI, manager) -> bool:
    """The one door through which the server keeps or lets go of a manager.

    Every path that would drop an agent manager whose agents have stopped
    asks here: the teardown's agents phase (``_shutdown_server_agents``), a
    failed fleet startup's rollback (``_lifespan_startup``), a standalone
    root's spawn manager (``_retain_standalone_spawn_manager``) and the next
    lifespan's start (``_release_agent_storage_owners``). The answer keys
    only on live facts (rv-4328-18 B2): a stopped agent's storage that has
    not let go, or a release the gate admitted that is still in flight.
    While either holds, the manager is kept in ``agent_managers_releasing``
    and every new lifespan is refused (``_require_retired_server_resources``).
    Otherwise it is let go: dropped from that list and from each server
    owner field that holds it. How a path ended (a held release, a failure)
    never decides it. Returns whether it was kept.
    """
    releases_pending = getattr(manager, "agent_releases_pending", None)
    kept = callable(releases_pending) and releases_pending() is True
    known = list(getattr(app.state, "agent_managers_releasing", None) or ())
    retained = [other for other in known if other is not manager]
    if kept:
        if len(retained) == len(known):
            logger.warning(
                "Agent shutdown completed, but a stopped agent's storage has "
                "not let go; a new lifespan is refused until it has."
            )
        retained.append(manager)
    else:
        for attribute in ("agent_manager", "startup_cleanup_agent_manager"):
            if getattr(app.state, attribute, None) is manager:
                setattr(app.state, attribute, None)
    app.state.agent_managers_releasing = retained
    return kept


def _retain_standalone_spawn_manager(app: FastAPI, agent) -> None:
    """Keep a stopped standalone root's own spawn manager, as a fleet's is kept.

    A standalone root's descendants live in a manager its Spawn feature owns,
    not on ``app.state``. A new lifespan would restore those descendants and
    reopen their databases, so the manager is kept
    (``_retain_releasing_agent_manager``) while a stopped descendant's storage
    has not let go (#4328).
    """
    manager = standalone_spawn_manager_of(agent)
    if manager is not None:
        _report_not_yet_released(manager)
        _retain_releasing_agent_manager(app, manager)


def _retain_standalone_agent_storage(app: FastAPI, attribute: str, agent) -> None:
    """Keep a stopped standalone agent's storage handle, never the agent.

    The standalone root's only release is a new lifespan, which reopens its
    databases. Its handle is kept in a release gate of the server's own while
    its storage has not let go, and that is reported as not yet released
    (#4328 case 5).
    """
    from kestrel_sovereign.storage.retirement import agent_storage_retirement_handle

    releases = getattr(app.state, "agent_resource_releases", None)
    if releases is None:
        releases = AgentResourceReleases()
    releases.retain(attribute, agent_storage_retirement_handle(agent))
    _report_not_yet_released(releases)
    app.state.agent_resource_releases = releases if releases.pending else None


def _release_agent_storage_owners(app: FastAPI) -> None:
    """Let go of owners kept only while a stopped agent's storage was in use.

    A kept manager (a fleet's, or a standalone root's spawn manager) and the
    standalone root's handles are let go once no live fact holds them: no
    storage that has not let go and no release in flight. Nothing recorded
    held or failed keeps them (rv-4328-18 B2).
    """
    for manager in list(getattr(app.state, "agent_managers_releasing", None) or ()):
        _retain_releasing_agent_manager(app, manager)
    releases = getattr(app.state, "agent_resource_releases", None)
    if releases is not None and not releases.pending:
        app.state.agent_resource_releases = None


def _split_lifecycle_cancellation(
    failure: BaseException | None,
) -> tuple[bool, BaseException | None]:
    """Separate cancellation leaves while preserving every ordinary failure."""
    from kestrel_sovereign.execution_custody import is_execution_control_error
    if failure is not None and is_execution_control_error(failure):
        return False, failure
    if isinstance(failure, asyncio.CancelledError):
        return True, None
    if isinstance(failure, BaseExceptionGroup):
        cancellation, remaining = failure.split(asyncio.CancelledError)
        return cancellation is not None, remaining
    return False, failure


async def _rollback_startup_agent_manager(
    manager, *, original_failure: BaseException | None = None,
) -> bool:
    """Drain a partially-started multi-agent manager before dropping it.

    Host scheduler startup happens after agents have been loaded.  Its failure
    must therefore not make the manager unreachable while those agents still
    own dispatchers or storage.  Keep the cleanup task alive through repeated
    cancellation and return whether the startup caller was cancelled.
    """
    cancelled, failure, _, withdrawal = await _run_lifespan_shutdown_phase(
        "server_startup:rollback_agents", manager.shutdown_all,
        resources=(manager,),
    )
    failure_cancelled, failure = _split_lifecycle_cancellation(failure)
    cancelled = cancelled or failure_cancelled
    terminal = execution_finite_error(
        original_failure, failure, withdrawal, retain_originals=True,
        prefer_cancellation=True, isolate_control_originals=True,
    )
    if terminal is not None and (is_execution_control_error(terminal) or (
        original_failure is not None and withdrawal is not None
    )):
        raise terminal
    if failure is not None:
        logger.warning(
            "Multi-agent startup rollback did not fully shut down loaded agents: %s",
            failure,
            exc_info=(type(failure), failure, failure.__traceback__),
        )
    elif failure_cancelled:
        logger.warning(
            "Multi-agent startup rollback was cancelled after its cleanup task "
            "reached a cancelled terminal state"
        )
    return cancelled


async def _run_lifespan_shutdown_phase(
    name: str,
    operation,
    *,
    resources=(),
) -> tuple[bool, BaseException | None, object | None, BaseException | None]:
    """Own one teardown phase, including partial startup, through cancellation.

    Each phase receives a distinct task.  A cancellation of the lifespan task
    therefore records cancellation but cannot stop the next independently
    owned phase from releasing its resources. Startup epilogues use this same
    admission boundary: a refused cleanup retains its actual original resource
    and closes the unstarted coroutine, never reporting successful retirement.
    """
    from kestrel_sovereign._async_ownership import (
        OwnedTaskAdmission,
        await_owned_task,
        create_owned_task,
        owned_task_error,
    )

    phase_task = None
    admission = OwnedTaskAdmission()
    withdrawal = None
    task_had_failure = True
    try:
        phase_task = create_owned_task(
            operation(), name=f"server_shutdown:{name}", retain_originals=True,
            admission=admission,
        )
    except BaseException as error:
        # The receipt gate prevents entry, but acceptance is not absence.
        # Join that actual accepted Task before independent phases proceed.
        phase_task = admission.task
        outcome = await await_owned_task(phase_task) if phase_task is not None else None
        withdrawal = outcome.cancellation if outcome is not None else None
        cancelled = withdrawal is not None
        failure = _unstarted_lifespan_phase_error(error, resources, owner=phase_task)
        failure = execution_finite_error(failure, outcome.error if outcome is not None else None, withdrawal,
                                         retain_originals=True, isolate_control_originals=True)
    else:
        caller = asyncio.current_task()
        cancelled = bool(caller is not None and caller.cancelling())
        outcome = await await_owned_task(phase_task)
        cancelled = cancelled or outcome.cancellation is not None
        failure, withdrawal = outcome.error, outcome.cancellation
        task_had_failure = owned_task_error(phase_task) is not None
    original_phase_failure = failure
    failure_cancelled, failure = _split_lifecycle_cancellation(failure)
    cancelled = cancelled or failure_cancelled
    if failure_cancelled:
        withdrawal = execution_observation_error(withdrawal, original_phase_failure)
    if failure is not None:
        logger.warning(
            "Server shutdown phase %r failed: %s",
            name,
            failure,
            exc_info=(type(failure), failure, failure.__traceback__),
        )
    result = None
    if not task_had_failure and phase_task is not None:
        result = phase_task.result()
    # Preserve the actual original withdrawal separately from physical child
    # success. A caller's native body receipt may only be known one level out.
    return cancelled, failure, result, withdrawal


def _unstarted_lifespan_phase_error(error: BaseException, resources, *, owner=None) -> BaseException:
    """Retain original resources whose phase could not safely enter."""
    if not resources:
        return error
    debt = RuntimeError("original server phase admission did not retire its resources")
    debt.__cause__ = error
    debt._kestrel_native_retirement_debts = tuple((resource, owner) for resource in resources)
    return debt


def _lifespan_shutdown_phase_resources(app: FastAPI, name: str | None = None) -> tuple:
    """Snapshot original owners immediately before a phase's Task admission.

    A refused coordinator has not entered any closer. These strong references
    describe unstarted retirement, not physical ACKs. Existing app ownership
    remains untouched, so recovery can still reach those original resources.
    """
    attributes = {
        "host-scheduler": ("host_scheduler_runner", "host_scheduler_storage"),
        "stop-cleanup": ("stop_cleanup_registry",),
        "unpublished-providers": (),
        "agents": ("agent_manager", "startup_cleanup_agent_manager", "agent", "startup_cleanup_agent",
                   "agent_resource_releases"),
        "host-features": (),
        "distributed-stop-invocations": ("distributed_invocation_registry",),
        "stop-receipts": ("distributed_invocation_registry", "stop_receipt_db"),
        "shared-agent-postgres": ("shared_agent_postgres_backend",),
        "phoenix": ("phoenix", "phoenix_task", "phoenix_start_task",
                    "phoenix_proxy_close_task", "phoenix_proxy_close_resource",
                    "phoenix_proxy_close_supervisor"),
    }
    resources = []
    for phase in attributes if name is None else (name,):
        resources.extend(getattr(app.state, attribute, None) for attribute in attributes[phase])
        if phase == "unpublished-providers":
            resources.extend(owner.provider for owner in (getattr(app.state, "unpublished_llm_owners", {}) or {}).values())
        elif phase == "agents":
            # A manager kept while a stopped agent's storage has not let go: a
            # fleet's stays ``agent_manager`` too, a standalone root's spawn
            # manager is only here (#4328).
            resources.extend(getattr(app.state, "agent_managers_releasing", None) or ())
        elif phase == "host-features":
            resources.extend(getattr(app.state, "host_features", ()) or ())
            context = getattr(app.state, "host_context", None)
            if context is not None:
                resources.extend(getattr(context, attribute, None) for attribute in (
                    "session_factory", "hold_evidence_db", "hold_db", "db",
                ))
    original = []
    for resource in resources:
        if resource is not None and all(resource is not known for known in original):
            original.append(resource)
    return tuple(original)


def _require_retired_server_resources(app: FastAPI) -> None:
    """Reject a new lifespan BEFORE any old ownership field can be reset.

    A previous lifespan's agent manager, or standalone storage handle, kept
    because a stopped agent's storage had not let go (or a release was still
    in flight) is let go here once neither holds; until then the new
    lifespan is refused (#4328).
    """
    _release_agent_storage_owners(app)
    previous = execution_finite_error(
        getattr(app.state, "_lifespan_teardown_error", None),
        getattr(app.state, "phoenix_proxy_close_error", None), retain_originals=True,
    )
    if _lifespan_shutdown_phase_resources(app) or previous is not None:
        raise RuntimeError(
            "previous server lifecycle resources must retire before restart"
        ) from previous


async def _shutdown_server_resources(
    app: FastAPI, *, original_failure: BaseException | None = None,
) -> tuple[bool, BaseException | None]:
    """Drain every server-owned teardown phase before reporting an outcome."""
    from kestrel_sovereign.execution_custody import execution_finite_error
    from kestrel_sovereign.multi_agent import process_manager

    logger.info("Server shutting down...")
    # The host's one shutdown budget (#4028): ``kestrel terminate`` sends
    # SIGKILL once it is spent, so remote work a stopping agent still waits
    # on is cancelled early enough for this lifespan to return before then.
    remote_work_deadline = (
        asyncio.get_running_loop().time()
        + process_manager.HOST_SHUTDOWN_REMOTE_WORK_SECONDS
    )
    cancelled = False
    first_failure: BaseException | None = None
    failures = []
    failed_phases = set()
    # Continue INDEPENDENT drains, not consumers' still-live dependencies.
    # In particular an unretired scheduler can still wake agents, and agents
    # still require their Hold context and Stop evidence until they retire.
    prerequisites = {
        "host-scheduler": (),
        "stop-cleanup": ("host-scheduler",),
        "unpublished-providers": ("host-scheduler",),
        "agents": ("host-scheduler", "stop-cleanup"),
        "host-features": ("host-scheduler", "agents"),
        "distributed-stop-invocations": ("host-scheduler", "stop-cleanup", "agents"),
        "stop-receipts": ("host-scheduler", "stop-cleanup", "agents", "distributed-stop-invocations"),
        "shared-agent-postgres": ("host-scheduler", "stop-cleanup", "agents", "unpublished-providers"),
        "phoenix": (),
    }

    withdrawals, finite_originals = [], []
    for name, operation in (
        ("host-scheduler", lambda: _shutdown_host_scheduler(app)),
        # The scheduler is now drained, so no cold wake can remount host
        # surfaces while teardown proceeds. Finish application-owned Stop
        # tails before their agent instances are released.
        ("stop-cleanup", lambda: _shutdown_stop_cleanup(app)),
        ("unpublished-providers", lambda: drain_unpublished_llm_owners(
            getattr(app.state, "unpublished_llm_owners", {}),
        )),
        ("agents", lambda: _shutdown_server_agents(
            app, remote_work_deadline=remote_work_deadline,
        )),
        # HostContext owns the fleet Hold store. Agent heartbeats, signals and
        # feature cleanup may still enter the universal turn seam until agent
        # shutdown is terminal, so that context must remain live through the
        # agents phase. The host scheduler above is already drained, preventing
        # late cold onboarding from remounting feature surfaces during teardown.
        ("host-features", lambda: _shutdown_host_features(app)),
        (
            "distributed-stop-invocations",
            lambda: _shutdown_distributed_invocations(app),
        ),
        ("stop-receipts", lambda: _shutdown_stop_receipts(app)),
        (
            "shared-agent-postgres",
            lambda: _shutdown_shared_agent_postgres_backend(app),
        ),
        ("phoenix", lambda: _shutdown_phoenix(app, withdrawals=withdrawals, finite_errors=finite_originals)),
    ):
        resources = _lifespan_shutdown_phase_resources(app, name)
        blocked_by = tuple(prerequisite for prerequisite in prerequisites[name]
                           if prerequisite in failed_phases)
        if resources and blocked_by:
            # Do not create even a coordinator for a dependent close. The
            # original app references and explicit unstarted debt remain live.
            failure = _unstarted_lifespan_phase_error(
                RuntimeError(f"Server shutdown phase {name!r} retains resources: "
                             f"unretired prerequisites {blocked_by!r}"), resources,
            )
            phase_cancelled, result, withdrawal = False, None, None
        else:
            phase_cancelled, failure, result, withdrawal = await _run_lifespan_shutdown_phase(
                name, operation, resources=resources,
            )
        if withdrawal is not None:
            withdrawals.append(withdrawal)
        cancelled = cancelled or phase_cancelled
        if result is True:
            # ``_shutdown_phoenix`` records cancellation that it observed while
            # joining its app-owned work.
            cancelled = True
        if failure is not None:
            failed_phases.add(name)
            failures.append(failure)

    if any(is_execution_control_error(error) for error in (original_failure, *failures, *finite_originals)):
        first_failure = execution_finite_error(
            original_failure, *failures, *finite_originals, *withdrawals, retain_originals=True,
            isolate_control_originals=True,
        )
    else:
        first_failure = execution_finite_error(*failures, retain_originals=True,
                                               isolate_control_originals=True)
    app.state._lifespan_teardown_error = first_failure
    return cancelled, first_failure


@asynccontextmanager
async def _lifespan_teardown_owner(app: FastAPI):
    """Make teardown own startup, the ``yield``, and all cancellation paths."""
    body_failure: BaseException | None = None
    try:
        yield
    except BaseException as exc:
        body_failure = exc
        raise
    finally:
        cancelled, teardown_failure = await _shutdown_server_resources(app, original_failure=body_failure)
        from kestrel_sovereign.execution_custody import (
            execution_finite_error,
            is_execution_control_error,
        )
        terminal = execution_finite_error(body_failure, teardown_failure, retain_originals=True,
                                           isolate_control_originals=True)
        if terminal is not None and is_execution_control_error(terminal):
            raise terminal
        # Preserve the original failure from startup/request lifespan body.  On
        # a normal exit, however, cleanup must make a terminal agent failure
        # visible only after Phoenix and every other phase have been drained.
        if body_failure is None:
            if cancelled:
                raise asyncio.CancelledError()
            if teardown_failure is not None:
                raise teardown_failure


async def _build_host_control_context(app: FastAPI, host_config) -> object:
    """Publish validated Hold state before any agent or scheduler can run."""

    from kestrel_sovereign import host_features as _hf
    from kestrel_sovereign.host_features.context import close_host_context_resources

    ctx = await _hf.build_host_context(config=_host_config_mapping(host_config))
    if getattr(ctx, "hold_store", None) is None:
        reason = str(getattr(ctx, "backend_error", "") or "unknown backend failure")
        await close_host_context_resources(ctx)
        raise RuntimeError(
            "Host Hold control state is unavailable before work admission: " + reason
        )
    app.state.host_context = ctx
    return ctx


@asynccontextmanager
async def _lifespan_startup(app: FastAPI):
    """Initialize server resources; outer lifespan ownership handles teardown."""
    _require_retired_server_resources(app)
    if (getattr(app.state, "unpublished_llm_owners", None)
            or getattr(app.state, "startup_cleanup_agent", None)):
        raise RuntimeError("unpublished provider/agent cleanup must retire before server restart")
    logger.info("Server starting up...")
    # No server reads a delegated ask key, and nothing it starts may inherit
    # one, however it was launched or whatever its .env holds (#4613).
    from kestrel_sovereign.auth import withhold_ask_api_key

    withhold_ask_api_key(os.environ)
    _set_startup_error(app, None)
    app.state.mandatory_feature_failures = []
    app.state.identity_readiness_failures = []
    app.state.scheduler_cold_agent_failures = []
    app.state.scheduler_readiness_failures = []
    app.state.scheduler_reconciling_failures = []
    # On a failed rollback this private owner remains reachable only to
    # teardown. It must never become the public routing manager.
    app.state.startup_cleanup_agent_manager = None
    app.state.startup_cleanup_agent = None
    app.state.host_features = []
    app.state.host_context = None
    app.state.host_ui_manifest = []
    # Establish the authentication boundary before launching any host-owned
    # resources. Direct uvicorn starts must obey the same fail-closed rule as
    # `kestrel start`; otherwise get_api_key() would mint an undiscoverable key
    # after the peer-visible bootstrap endpoint has already been disabled.
    multi_agent_env = os.environ.get("KESTREL_MULTI_AGENT", "").lower() in (
        "1", "true", "yes"
    )
    multi_agent_path = resolve_multi_agent_path(os.environ)
    fleet_host = multi_agent_env or multi_agent_path.exists()
    # Recorded before anything can fail: a fleet host whose startup fails
    # before it publishes its registry keeps serving, and must still never
    # bootstrap its out-of-band key (#3904). See _is_fleet_host.
    app.state.fleet_host = fleet_host
    if fleet_host:
        _require_multi_agent_host_api_key(os.environ)
    # Before any resource opens, so a bad [tracing] section leaves nothing to
    # clean up.
    app.state.http_trace_settings = load_http_trace_settings()
    from kestrel_sovereign.a2a.native_publication import (
        NativeHostingConfiguration,
        validate_native_fleet_options,
    )

    validate_native_fleet_options(os.environ, fleet_host=fleet_host)
    app.state.required_a2a_card_keys = frozenset()
    if "KESTREL_DEMO_SEED_MANIFEST" in os.environ:
        native_config = NativeHostingConfiguration.from_environment(os.environ, fleet_host=fleet_host)
        app.state.required_a2a_card_keys = frozenset(native_config.seeded_registrations)
    if "KESTREL_A2A_PEER_POLICY" in os.environ:
        from kestrel_sovereign.a2a.native_standalone import validate_native_peer_policy

        validate_native_peer_policy(os.environ, fleet_host=fleet_host)

    await _initialize_stop_receipts(app)

    # --- Host-supervised Phoenix trace backend (issue #2570) ---
    # Before agents start, so the defaulted KESTREL_OTEL_PROJECT is on
    # os.environ when subprocess agents inherit the env. No OTLP endpoint is
    # set here (#4668): that is the operator's choice.
    await _start_phoenix_supervision(app)

    if fleet_host:
        # --- Multi-agent mode ---
        manager = None
        try:
            from kestrel_sovereign.multi_agent.agent_manager import AgentManager
            from kestrel_sovereign.multi_agent.config import MultiAgentConfig

            multi_agent_runtime_base = Path.cwd()
            multi_agent_runtime_env = os.environ
            active_roster_path = host_registry_path(
                multi_agent_runtime_env, multi_agent_runtime_base,
                selected_path=multi_agent_path,
            )
            config = MultiAgentConfig.load(
                active_roster_path,
                auto_discover_fallback=True,
                runtime_env=multi_agent_runtime_env,
                runtime_base=multi_agent_runtime_base,
            )
            _apply_platform_host_port(config, os.environ)
            manager = AgentManager(
                base_data_dir=multi_agent_runtime_base,
                execution_custody_factory=_standalone_runtime_execution_custody,
                startup_config_path=active_roster_path,
                startup_roster_source_path=multi_agent_path,
                startup_runtime_env=multi_agent_runtime_env,
                mcp_oauth_host_policy=getattr(app.state, "mcp_oauth_policy", None),
            )
            # Registry persistence is deliberately ordered before roster
            # persistence during spawn. Repair and contextually validate that
            # crash window before creating Hold custody: a registry-only child
            # is part of the effective writable roster even when TOML has not
            # caught up yet. Doing this inside load_from_config is too late for
            # both custody creation and scheduler preflight.
            config = manager.reconcile_spawn_authority_restart_roster(config)
            host_context = await _build_host_control_context(app, config)
            manager.bind_hold_store(host_context.hold_store)
            shared_postgres_backend = await _start_shared_agent_postgres_backend(app)
            if shared_postgres_backend is not None:
                manager.bind_shared_postgres_backend(shared_postgres_backend)
            app.state.agent_manager = manager
            host_context_publication_gate = asyncio.Event()
            app.state.host_context_publication_gate = host_context_publication_gate
            set_host_context_gate = getattr(
                manager, "set_host_context_publication_gate", None
            )
            if callable(set_host_context_gate):
                set_host_context_gate(host_context_publication_gate)
            # Persistence context for runtime agent creation (#2358): when the
            # deployment is DRIVEN BY a multi_agent.toml, a UI-created agent
            # must be appended there or it vanishes on restart (startup loads
            # the file whenever it exists). Auto-discovered deployments need no
            # write — their agents re-discover from agent_data/ on boot.
            app.state.multi_agent_config = config
            app.state.multi_agent_config_path = (
                active_roster_path if active_roster_path.exists() else None
            )
            # Endpoint roster reloads must validate against the same live
            # environment and project base as startup. Reconstructing the
            # context from the config file lets a project .env override an
            # already-exported host custody path and makes one valid roster
            # alternate between accepted and rejected while the host runs.
            app.state.multi_agent_runtime_env = multi_agent_runtime_env
            app.state.multi_agent_runtime_base = multi_agent_runtime_base
            if app.state.multi_agent_config_path is not None:
                # Every read-modify-write of multi_agent.toml shares one async
                # mutation boundary.  In particular, removal resolves the
                # registered DID asynchronously; without this lock a concurrent
                # spawn could commit while removal later saved its stale
                # pre-await snapshot and silently erased the new registration.
                created_agent_registry_lock = asyncio.Lock()

                async def persist_created_agent_registration(
                    name,
                    agent_config,
                    authority_chain,
                ):
                    """Merge a child only beneath a durable authority chain."""

                    async with created_agent_registry_lock:
                        current = MultiAgentConfig.from_file(
                            app.state.multi_agent_config_path
                        )
                        child_matches = [
                            existing
                            for existing in current.agents
                            if existing.casefold() == name.casefold()
                        ]
                        if child_matches and (
                            child_matches != [name]
                            or current.agents[name] != agent_config
                        ):
                            raise RuntimeError(
                                f"Agent {name!r} conflicts with the startup registry"
                            )
                        if not authority_chain:
                            raise RuntimeError(
                                "Persistent child has no restart-registered "
                                "authority chain"
                            )
                        from kestrel_sovereign.multi_agent.config import (
                            LocalAgentConfig,
                        )

                        witnessed_registrations = []
                        seen_names = set()
                        seen_dids = set()
                        for authority_name, authority_did in authority_chain:
                            canonical_authority = authority_name.casefold()
                            if (
                                canonical_authority in seen_names
                                or authority_did in seen_dids
                            ):
                                raise RuntimeError(
                                    "Persistent child restart-registered authority "
                                    "chain is ambiguous"
                                )
                            seen_names.add(canonical_authority)
                            seen_dids.add(authority_did)
                            matches = [
                                existing
                                for existing in current.agents
                                if existing.casefold() == canonical_authority
                            ]
                            if len(matches) != 1:
                                raise RuntimeError(
                                    "Persistent child restart-registered authority "
                                    "is missing or ambiguous"
                                )
                            registered_name = matches[0]
                            registered_config = current.agents[registered_name]
                            if not isinstance(registered_config, LocalAgentConfig):
                                raise RuntimeError(
                                    "Persistent child authority is not a local "
                                    "restart-registered agent"
                                )
                            if registered_config.autostart is not True:
                                raise RuntimeError(
                                    "Persistent child authority must autostart so "
                                    "its signed descendant can verify on cold restart"
                                )
                            registered_did = await manager.resolve_registered_agent_id(
                                registered_name,
                                registered_config,
                                require_config_identity=True,
                            )
                            if registered_did != authority_did:
                                raise RuntimeError(
                                    "Persistent child restart-registered authority "
                                    "identity does not match the verified runtime chain"
                                )
                            witnessed_registrations.append(
                                (registered_name, registered_config)
                            )

                        # DID resolution performs storage I/O. Re-read and CAS
                        # every witnessed ancestor before adding the child so an
                        # operator edit cannot swap or remove authority during
                        # the await and still receive a durable descendant.
                        fresh = MultiAgentConfig.from_file(
                            app.state.multi_agent_config_path
                        )
                        for registered_name, registered_config in (
                            witnessed_registrations
                        ):
                            fresh_matches = [
                                existing
                                for existing in fresh.agents
                                if existing.casefold() == registered_name.casefold()
                            ]
                            if (
                                fresh_matches != [registered_name]
                                or fresh.agents[registered_name] != registered_config
                            ):
                                raise RuntimeError(
                                    "Persistent child restart-registered authority "
                                    "changed during identity resolution"
                                )
                        fresh_child_matches = [
                            existing
                            for existing in fresh.agents
                            if existing.casefold() == name.casefold()
                        ]
                        if fresh_child_matches and (
                            fresh_child_matches != [name]
                            or fresh.agents[name] != agent_config
                        ):
                            raise RuntimeError(
                                f"Agent {name!r} conflicts with the "
                                "startup registry"
                            )
                        if not fresh_child_matches:
                            fresh.agents[name] = agent_config
                            type(fresh).model_validate(fresh.model_dump())
                            fresh.save(app.state.multi_agent_config_path)
                        app.state.multi_agent_config = fresh

                async def remove_created_agent_registration(
                    name,
                    expected_agent_id,
                ):
                    """CAS-remove one persistent child and return compensation."""

                    async with created_agent_registry_lock:
                        current = MultiAgentConfig.from_file(
                            app.state.multi_agent_config_path
                        )
                        matches = [
                            existing
                            for existing in current.agents
                            if existing.casefold() == name.casefold()
                        ]
                        if len(matches) != 1:
                            raise RuntimeError(
                                "Persistent spawned child startup registration is "
                                "missing or ambiguous; destructive offboarding refused"
                            )
                        persisted_name = matches[0]
                        registered_config = current.agents[persisted_name]
                        from kestrel_sovereign.multi_agent.config import (
                            LocalAgentConfig,
                        )

                        if not isinstance(registered_config, LocalAgentConfig):
                            raise RuntimeError(
                                "Persistent spawned child is not a local hosted registration"
                            )
                        registered_agent_id = await manager.resolve_registered_agent_id(
                            persisted_name,
                            registered_config,
                            require_config_identity=True,
                        )
                        if registered_agent_id != expected_agent_id:
                            raise RuntimeError(
                                "Persistent spawned child identity changed before "
                                "startup-registration removal"
                            )
                        # DID resolution performs storage I/O. The in-process
                        # lock excludes our own hooks but cannot exclude an
                        # operator or another process editing multi_agent.toml.
                        # Re-read and CAS the exact registration we witnessed;
                        # saving the pre-await object would erase unrelated
                        # concurrent edits.
                        fresh = MultiAgentConfig.from_file(
                            app.state.multi_agent_config_path
                        )
                        fresh_matches = [
                            existing
                            for existing in fresh.agents
                            if existing.casefold() == persisted_name.casefold()
                        ]
                        if len(fresh_matches) != 1:
                            raise RuntimeError(
                                "Persistent spawned child startup registration "
                                "changed during identity resolution"
                            )
                        fresh_name = fresh_matches[0]
                        if fresh.agents[fresh_name] != registered_config:
                            raise RuntimeError(
                                "Persistent spawned child startup registration "
                                "changed during identity resolution"
                            )
                        current = fresh
                        persisted_name = fresh_name
                        removed_config = current.agents.pop(persisted_name)
                        type(current).model_validate(current.model_dump())
                        current.save(app.state.multi_agent_config_path)
                        app.state.multi_agent_config = current

                    async def restore_registration() -> None:
                        async with created_agent_registry_lock:
                            fresh = MultiAgentConfig.from_file(
                                app.state.multi_agent_config_path
                            )
                            if any(
                                existing.casefold() == persisted_name.casefold()
                                for existing in fresh.agents
                            ):
                                raise RuntimeError(
                                    "Persistent child registration changed concurrently; "
                                    "refusing compensation overwrite"
                                )
                            fresh.agents[persisted_name] = removed_config
                            type(fresh).model_validate(fresh.model_dump())
                            fresh.save(app.state.multi_agent_config_path)
                            app.state.multi_agent_config = fresh

                    return restore_registration

                manager.set_created_agent_persistence_hook(
                    persist_created_agent_registration
                )
                manager.set_created_agent_registration_removal_hook(
                    remove_created_agent_registration
                )
            app.state.agent = None  # No single default agent
            # Registration is the one path shared by autostart, runtime
            # creation, spawning, and scheduler cold wakes.  Install the
            # app-owned onboarding hook before the first initializer publishes
            # so every tenant receives A2A + feature integration.
            manager.set_agent_registration_hook(
                lambda name, agent: _onboard_host_registered_agent(
                    app, manager, name, agent
                )
            )
            distributed_stop = getattr(
                app.state, "distributed_invocation_registry", None
            )
            if distributed_stop is not None:
                set_pre_initialize = getattr(
                    type(manager), "set_agent_pre_initialize_hook", None
                )
                if callable(set_pre_initialize):
                    set_pre_initialize(
                        manager,
                        lambda _name, agent: _attach_stop_runtime(app, agent),
                    )
            # Seed the database-global scheduler provenance and every local
            # DID's durable protocol row before concurrent agent
            # initialization and post-load default seeding.
            await _prepare_shared_postgres_scheduler_protocol(app, manager, config)

            def _warn_unpublished_cohosts(roster: tuple[str, ...]) -> None:
                # Onboarding reads publication from this same environment.
                # Without a public base URL the host still starts healthy, so
                # say so before any agent can attempt a co-hosted send. The
                # roster is what this load starts: an autostart=false
                # registration is not a co-hosted peer (#3872).
                try:
                    from kestrel_sovereign.a2a.native_publication import (
                        unpublished_cohost_warning,
                    )

                    unpublished = unpublished_cohost_warning(
                        multi_agent_runtime_env,
                        agents=len(roster),
                        host_port=config.host.port,
                    )
                except Exception:
                    # A diagnostic must never stop the host it describes:
                    # load_from_config propagates this hook's exceptions.
                    logger.warning(
                        "Could not check whether this host publishes native "
                        "A2A for its co-hosted agents",
                        exc_info=True,
                    )
                    return
                if unpublished is not None:
                    logger.warning(unpublished)

            # Scheduler preflight seeded authority from this exact reconciled
            # roster. Do not let load_from_config re-read multi_agent.toml after
            # that await and switch runtime tenants without re-seeding the
            # scheduler's authorization map.
            loaded = await manager.load_from_config(
                config,
                restart_roster_reconciled=True,
                before_initialize=_warn_unpublished_cohosts,
            )
            logger.info(f"Multi-agent mode: {loaded} agent(s) loaded")

            # Fleet-idleness (#F235) is wired at the AgentManager's single
            # registration point, so every agent — startup or dynamically
            # woken — gets the co-hosted-agents provider and no tenant can
            # bypass the whole-host-restart gate.

            # Lifecycle hardening (#377): surface per-agent init failures
            # — without this, a multi-agent host whose providers all failed
            # would report healthy startup while every agent was mute.
            init_failures = manager.init_failures
            app.state.mandatory_feature_failures = [
                record
                for name, exc in init_failures
                if (
                    record := _mandatory_feature_failure_record(name, exc)
                ) is not None
            ]
            app.state.identity_readiness_failures = [
                record
                for name, exc in init_failures
                if (
                    record := _identity_readiness_failure_record(name, exc)
                ) is not None
            ]
            if init_failures and loaded == 0:
                # Every configured agent failed to initialize. Treat the
                # whole host as broken so /health reports it.
                _set_startup_error(
                    app,
                    RuntimeError(
                        "Multi-agent startup: no agents initialized. "
                        f"{len(init_failures)} failures — "
                        + "; ".join(
                            f"{name}: {type(exc).__name__}: {exc}"
                            for name, exc in init_failures[:5]
                        )
                    ),
                )
            elif init_failures:
                # Partial failure: some agents up, some not. Log loudly so
                # operators see the gap. Not a startup error (the host can
                # still serve the agents that did come up), but the partial
                # state must be visible in logs.
                for name, exc in init_failures:
                    logger.error(
                        f"Multi-agent partial failure: agent '{name}' failed "
                        f"to initialize — {type(exc).__name__}: {exc}"
                    )

            # A shared PostgreSQL database can carry schedules for agents that
            # are intentionally cold at host boot.  Start the fleet-owned
            # runner only in that topology; SQLite installations retain the
            # longstanding agent-scoped runner and never share schedule rows.
            await _start_host_scheduler(app, manager, config)
        except BaseException as e:
            rollback_cancelled = False
            rollback_complete = manager is None
            rollback_failure = None
            if manager is not None:
                try:
                    rollback_cancelled = await _rollback_startup_agent_manager(manager, original_failure=e)
                except BaseException as error:
                    rollback_failure = error
                # A rollback whose agents all stopped is still incomplete
                # while a stopped agent's storage has not let go: the manager
                # is kept for teardown, which refuses a new lifespan until it
                # has (#4328).
                rollback_complete = not manager.list_agents() and not (
                    _retain_releasing_agent_manager(app, manager)
                )
            terminal = execution_finite_error(
                e, rollback_failure, retain_originals=True,
                isolate_control_originals=True,
            )
            if manager is not None and (not rollback_complete or (
                terminal is not None and is_execution_control_error(terminal)
            )):
                # Keep the actual manager for outer teardown, never public
                # routing. Compose once without mutating the original startup
                # receipt or dropping the original rollback-admission failure.
                app.state.startup_cleanup_agent_manager = manager
                app.state.agent_manager = None
            if terminal is not None and is_execution_control_error(terminal):
                raise terminal
            if not isinstance(e, Exception):
                raise
            if rollback_failure is not None:
                raise rollback_failure
            identity_record = _identity_readiness_failure_record("default", e)
            if identity_record is not None:
                logger.error(
                    "Error during multi-agent startup: %s "
                    "(code=%s, cause_type=%s)",
                    e,
                    identity_record["error_code"],
                    identity_record["cause_type"],
                )
                app.state.identity_readiness_failures = [identity_record]
            else:
                logger.error(
                    f"Error during multi-agent startup: {e}",
                    exc_info=True,
                )
            if rollback_complete:
                app.state.agent_manager = None
            app.state.agent = None
            _set_startup_error(app, e)
            if rollback_cancelled:
                raise asyncio.CancelledError()
    else:
        # --- Single-agent mode (original behavior) ---
        app.state.agent_manager = None
        llm_service = None
        execution_custody = None
        constructed_agent = None
        captured = ()
        try:
            db_backend = os.environ.get("KESTREL_DB_BACKEND", "sqlite")
            database_url = os.environ.get("KESTREL_DATABASE_URL")
            storage_dir = runtime_path_env(AGENT_DB_PATH_ENV, os.getcwd())
            db_path = os.path.join(storage_dir, "kestrel_prime.db")

            if db_backend.lower() == "postgres" and database_url:
                logger.info("Using PostgreSQL backend for Kestrel")
                agent_did = await get_agent_did_async(
                    storage_dir,
                    db_backend="postgres",
                    database_url=database_url,
                )
            else:
                agent_did = await get_agent_did_async(storage_dir)

            # Identity/database verification must precede the first Hold schema
            # or custody write. A misconfigured single-agent process must not
            # bind another deployment's pre-Hold database to this host's
            # evidence service before refusing the DID mismatch.
            verify_identity_isolation(agent_did)
            host_context = await _build_host_control_context(app, None)

            execution_custody = _standalone_runtime_execution_custody(
                "default", agent_did, None,
            )
            from kestrel_sovereign.execution_custody import (
                bind_execution_custody_snapshot,
            )

            captured = () if execution_custody is None else (execution_custody,)
            # Single-agent mode owns the same original process lifetime as
            # AgentManager. Validate it and ambient admission before clients
            # can be constructed; the agent retains this exact object.
            with bind_execution_custody_snapshot(captured):
                llm_service = LLMService()
            if db_backend.lower() == "postgres" and database_url:
                app.state.agent = KestrelAgent(
                    did=agent_did,
                    storage_path=db_path,
                    llm_service=llm_service,
                    database_url=database_url,
                    db_backend="postgres",
                    execution_custody=execution_custody,
                )
            else:
                app.state.agent = KestrelAgent(
                    did=agent_did,
                    storage_path=db_path,
                    llm_service=llm_service,
                )
                logger.info(f"Using SQLite backend for Kestrel: {db_path}")

            constructed_agent = app.state.agent

            app.state.agent._hold_store = host_context.hold_store

            host_context_publication_gate = asyncio.Event()
            app.state.host_context_publication_gate = host_context_publication_gate
            app.state.agent._host_context_publication_gate = (
                host_context_publication_gate
            )
            app.state.agent._mcp_oauth_host_policy = getattr(
                app.state, "mcp_oauth_policy", None
            )
            app.state.agent.defer_agent_readiness_to_host()
            _attach_stop_runtime(app, app.state.agent)

            # Lifecycle hardening: provider availability (#377) is verified
            # inside KestrelAgent.initialize so every boot path — including
            # the multi-agent AgentManager path above — gets the same check.
            await app.state.agent.initialize()
            await _onboard_single_agent_native(app, app.state.agent)
            await _onboard_single_agent_mcp(app, app.state.agent)
            logger.info(f"Kestrel Agent initialized and ready (backend: {db_backend})")
        except BaseException as e:
            from kestrel_sovereign.execution_custody import (
                retire_process_runtime_custody,
            )

            # Failed birth must deny surviving provider children BEFORE the
            # first cleanup await, including cancellation during initialize.
            retire_process_runtime_custody(execution_custody)
            if constructed_agent is not None:
                # Initialization owns more than its provider: rollback may
                # retain cognition, storage, or a joinable native continuation.
                # Withdraw routing but keep the actual Agent for host teardown.
                app.state.startup_cleanup_agent = constructed_agent
                if is_execution_control_error(e):
                    constructed_agent._remember_shutdown_control(e)
            app.state.agent = None
            cleanup_cancelled = False
            if llm_service is not None and constructed_agent is None:
                owners = getattr(app.state, "unpublished_llm_owners", None)
                if owners is None:
                    owners = app.state.unpublished_llm_owners = {}
                close_error = None
                try:
                    await retire_unpublished_llm(owners, "default", llm_service, captured)
                except BaseException as error:
                    close_error = error
                if close_error is not None:
                    terminal = execution_finite_error(e, close_error)
                    if terminal is not None and is_execution_control_error(terminal):
                        raise terminal
                    if isinstance(close_error, asyncio.CancelledError):
                        cleanup_cancelled = True
                    logger.warning(
                        "Could not close LLM service after failed single-agent startup (cause_type=%s)",
                        type(close_error).__name__,
                    )
            if not isinstance(e, Exception):
                raise
            mandatory_record = _mandatory_feature_failure_record("default", e)
            identity_record = _identity_readiness_failure_record("default", e)
            if identity_record is not None:
                logger.error(
                    "Error during startup: %s (code=%s, cause_type=%s)",
                    e,
                    identity_record["error_code"],
                    identity_record["cause_type"],
                )
                app.state.identity_readiness_failures = [identity_record]
            else:
                logger.error(f"Error during startup: {e}", exc_info=True)
            if mandatory_record is not None:
                app.state.mandatory_feature_failures = [mandatory_record]
            _set_startup_error(app, e)
            if cleanup_cancelled:
                raise asyncio.CancelledError()

    # Per-feature static asset mounts (#2043). Done BEFORE router mounting so the
    # feature routers stay the trailing block _unmount_feature_routers deletes.
    _mount_feature_ui_assets(app)

    # Dynamic router mounting: features contribute routers via get_router()
    _mount_feature_routers(app)

    # Server-side demo-mode classification (#766). Done after agents are
    # loaded so the rail knows whether to treat destructive ops as safe.
    from kestrel_sovereign.security.demo_isolation import classify_server_mode
    if getattr(app.state, "agent_manager", None):
        loaded = app.state.agent_manager.list_agents()
        app.state.demo_mode = classify_server_mode(loaded)
    elif getattr(app.state, "agent", None):
        app.state.demo_mode = classify_server_mode(
            {"_default": app.state.agent}
        )
    else:
        app.state.demo_mode = False
    if app.state.demo_mode:
        logger.info(
            "[demo-mode] this server is restricted to demo-scoped agents — "
            "destructive ops on live agents will be refused"
        )
    else:
        logger.info(
            "[demo-mode] live server — destructive ops on live agents "
            "require the X-Kestrel-Allow-Destructive header"
        )

    # --- Host-scoped features (issue #2293, consolidated onto server:app in
    # #2382) ---
    # Discover + mount host features at the host root (no agent prefix, no
    # get_agent dependency), aggregate their host-scoped UI, and run their host
    # lifecycle on the fleet HostContext already validated before agent work
    # admission. Contributions mount after agent setup, but Hold custody does
    # not wait for them. Reversible imperative failures remain isolated; an
    # invalid complete contribution set fails startup before mounted state is
    # changed.
    from kestrel_sdk.features import ContributionContractError

    from kestrel_sovereign import host_features as _hf
    from kestrel_sovereign.features.contribution_runtime import (
        FeatureContributionRuntimeError,
    )
    from kestrel_sovereign.paths import project_dir as _host_project_dir

    replacing_host_state = bool(app.state.host_features)
    candidate_ctx = app.state.host_context
    candidate_started = []
    try:
        # Resolve the host manifest from the resolved PROJECT_DIR (KESTREL_HOME /
        # marker walk-up / ~/.kestrel), NOT Path.cwd(). A service launched under
        # KESTREL_HOME, systemd, cron, or a direct path may have a CWD that
        # misses the real manifest — reading from CWD there would let a
        # host-disabled feature still mount (issue #2293 P2).
        features = _hf.instantiate_host_features(
            manifest_path=_host_project_dir() / _hf.HOST_MANIFEST_FILENAME,
        )
        ctx = candidate_ctx
        if ctx is None:
            raise RuntimeError(
                "Host features cannot start without validated Hold control state"
            )
        if features:
            # Validate and activate the complete prospective contribution set
            # before changing any already-valid mounted host surface.
            started_features = await _hf.start_host_features(features, ctx)
            # Backward-compatible with host integrations that still return
            # ``None`` from the lifecycle hook: the canonical runtime returns
            # the exact successfully-started set.
            if started_features is None:
                started_features = features
            candidate_started = list(started_features)
            runtime = getattr(ctx, "feature_contribution_runtime", None)
            host_context_registry = (
                None if runtime is None else runtime.context_clause_registry
            )
            manager = getattr(app.state, "agent_manager", None)
            default_agent = getattr(app.state, "agent", None)
            if manager is not None:
                manager.validate_host_context_clause_registry(
                    host_context_registry
                )
                if runtime is not None:
                    manager.validate_host_service_resolver(runtime.operator_registry)
            elif default_agent is not None:
                default_agent.validate_host_context_clause_registry(
                    host_context_registry
                )
                if runtime is not None:
                    default_agent.validate_host_service_resolver(runtime.operator_registry)
            # Refuse a retired agent binding before publishing candidate routes
            # or UI. The actual bind still revalidates the original lifecycle.
            if replacing_host_state:
                _hf.unmount_host_features(app)
            # A feature whose router does not mount is stopped and recorded
            # as not loaded, so it is neither published nor reported healthy.
            candidate_started = await _hf.mount_started_host_feature_routers(
                app, candidate_started, ctx
            )
            _hf.mount_host_feature_ui(app, candidate_started)
            app.state.host_features = list(candidate_started)
            app.state.host_context = ctx
            if runtime is not None:
                app.state.host_operator_registry = runtime.operator_registry
                app.state.host_wait_registry = runtime.wait_registry
                app.state.host_signal_registry = runtime.source_registry
                app.state.host_permission_defaults_registry = (
                    runtime.permission_defaults_registry
                )
                app.state.host_setup_step_registry = runtime.setup_step_registry
                app.state.host_context_clause_registry = host_context_registry
                if manager is not None:
                    manager.bind_host_context_clause_registry(
                        host_context_registry
                    )
                elif default_agent is not None:
                    default_agent.bind_host_context_clause_registry(
                        host_context_registry
                    )
                _bind_host_services(app, runtime.operator_registry)
            logger.info("Host features initialized: %d", len(candidate_started))
        else:
            # The fleet control store is host infrastructure, not an optional
            # feature side effect. Hold authority must therefore exist on the
            # default zero-feature installation as well.
            app.state.host_features = []
            app.state.host_context = ctx
            logger.info("Host features initialized: 0")
    except BaseException as exc:  # noqa: BLE001 - close unpublished context
        from kestrel_sovereign.host_features.context import (
            _retained_host_cleanup_error,
        )

        # Terminal selection may preserve an ordinary opening error ahead of
        # unsafe declarative rollback. Consult the SAME retained inventory,
        # not only that error's type, before publishing host policy/readiness.
        retained_cleanup = (
            None
            if candidate_ctx is None
            else _retained_host_cleanup_error(candidate_ctx)
        )
        failures = [exc] if retained_cleanup is None else [exc, retained_cleanup]
        try:
            _bind_host_services(app, getattr(candidate_ctx, "operator_registry", None), retiring=True)
        except BaseException as binding_error:
            failures.append(binding_error)
        fatal = retained_cleanup is not None or isinstance(
            exc,
            (ContributionContractError, FeatureContributionRuntimeError),
        ) or not isinstance(exc, Exception) or is_execution_control_error(exc)
        if not fatal:
            logger.warning("Host feature initialization failed: %s", exc)
        try:
            if candidate_ctx is not None and candidate_started:
                await _hf.stop_host_features(candidate_started, candidate_ctx)
        except BaseException as cleanup_error:
            failures.append(cleanup_error)
        try:
            # A future replacement context might still fail before publication;
            # close only that unpublished candidate. The boot Hold context is
            # published before agents start and remains teardown-owned even when
            # an optional contribution fails to mount.
            if (
                candidate_ctx is not None
                and getattr(app.state, "host_context", None) is not candidate_ctx
            ):
                from kestrel_sovereign.host_features.context import (
                    close_host_context_resources,
                )

                await close_host_context_resources(candidate_ctx)
        except BaseException as cleanup_error:
            failures.append(cleanup_error)
        if fatal or len(failures) > 1:
            # Complete prospective-set rejection is a startup failure, not an
            # optional-feature warning. Prior valid state remains visible.
            raise execution_finite_error(*failures, retain_originals=True)

    # No cognition turn may cross startup with the agent-only clause view.
    # This includes overdue standalone schedules armed from on_agent_ready and
    # the shared PostgreSQL runner, which may already have claimed work.  Host
    # contribution validation/binding above is the publication boundary.
    host_context_publication_gate = getattr(
        app.state, "host_context_publication_gate", None
    )
    if host_context_publication_gate is not None:
        host_context_publication_gate.set()
    await _complete_deferred_agent_readiness(app)

    # Initialize OpenTelemetry tracing (no-op if packages not installed)
    setup_tracing()

    yield


async def _complete_deferred_agent_readiness(app: FastAPI) -> None:
    """Run ready hooks postponed until host prompt policy was published."""

    manager = getattr(app.state, "agent_manager", None)
    if manager is not None:
        complete_manager_readiness = getattr(
            manager,
            "complete_deferred_agent_readiness",
            None,
        )
        if callable(complete_manager_readiness):
            await complete_manager_readiness()
            return
        agents = [
            manager.get_agent(name)
            for name in manager.list_agents()
        ]
    else:
        agent = getattr(app.state, "agent", None)
        agents = [] if agent is None else [agent]

    seen: set[int] = set()
    for agent in agents:
        if agent is None or id(agent) in seen:
            continue
        seen.add(id(agent))
        complete = getattr(agent, "complete_deferred_agent_readiness", None)
        if callable(complete):
            await complete()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage startup and cancellation-safe teardown for the server."""
    # Rejected entry must not install another teardown owner over resources
    # still owned by a previous lifecycle. Recovery drains them explicitly.
    _require_retired_server_resources(app)
    # Outermost, so a stall during startup or teardown is named too (#3806).
    with event_loop_stall_watchdog():
        async with _lifespan_teardown_owner(app):
            async with _lifespan_startup(app):
                yield


app = FastAPI(lifespan=lifespan, telemetry=fastapi_telemetry_config())
from kestrel_sovereign.security.request_auth import RequestAuthenticationService

from kestrel_sovereign.mcp_oauth import MCPOAuthHostPolicy, is_mcp_oauth_issuer_callback

app.state.mcp_oauth_policy = MCPOAuthHostPolicy.from_environment(os.environ)
app.state.request_authentication = RequestAuthenticationService(
    api_key=lambda: get_api_key(generate_if_missing=False),
)
register_api_error_handlers(app)


# ---------------------------------------------------------------------------
# ASGI-level multi_agent routing for /api/agents/{name}/...
#
# Why this AND `agent_routing_middleware` below: FastAPI's
# @app.middleware("http") only fires on HTTP scope. WebSocket upgrades
# (e.g. /api/agents/Nellie/voice/chat) bypass it entirely, so the
# downstream WS handler can't resolve the agent and 4503's. This
# class-based ASGI middleware sees both http and websocket scopes and
# does the same prefix-strip + agent-resolve for either. The HTTP-only
# version downstream is kept as a safety net in case middleware order
# matters for some flow we haven't enumerated.
# ---------------------------------------------------------------------------


_AGENT_PATH_RE_ASGI = re.compile(r"^/api/agents/([^/]+)/(.+)$")
_ENCODED_AGENT_PATH_RE_ASGI = re.compile(r"^/api/agent-routes/([^/]+)/(.+)$")


def _routed_agent_path(path: str) -> tuple[str, str] | None:
    """Resolve legacy literal or lossless encoded host-agent paths."""

    match = _AGENT_PATH_RE_ASGI.match(path)
    if match:
        return match.group(1), match.group(2)
    match = _ENCODED_AGENT_PATH_RE_ASGI.match(path)
    if not match:
        return None
    from kestrel_sovereign.multi_agent.route_name import decode_agent_route_name

    try:
        return decode_agent_route_name(match.group(1)), match.group(2)
    except ValueError:
        return None


def _agent_not_found_response(
    agent_name: str,
    *,
    correlation_id: str | None = None,
) -> Response:
    """Return the shared public error contract for an unknown host agent."""
    message = f"Agent '{agent_name}' not found"
    return api_error_response(
        status_code=404,
        code="agent_not_found",
        message=message,
        correlation_id=correlation_id,
    )


def _native_route_kind(scope) -> str | None:
    """Classify the installed SDK objects once for auth and prefix routing."""
    application = scope.get("app")
    native = getattr(getattr(application, "state", None), "native_a2a_http", None)
    if native is not None:
        from kestrel_sovereign.a2a.native_routes import NativeA2AHTTPRegistry

        if not isinstance(native, NativeA2AHTTPRegistry):
            raise TypeError("Host native A2A routes require their published registry")
        if native.admits_public_card(scope):
            return "card"
        if native.admits(scope):
            return "peer"
    mcp = getattr(getattr(application, "state", None), "native_mcp_http", None)
    if mcp is not None:
        from kestrel_sovereign.mcp_server.transport import NativeMCPHTTPRegistry

        if not isinstance(mcp, NativeMCPHTTPRegistry):
            raise TypeError("Host native MCP routes require their published registry")
        if mcp.admits(scope):
            return "mcp"
    return None


def _route_agent_scope(scope) -> str | None:
    """Route operator surfaces; SDK peer/card routes retain their installed paths."""
    if _native_route_kind(scope) is not None:
        return None
    application = scope.get("app")
    manager = getattr(getattr(application, "state", None), "agent_manager", None)
    if manager is None:
        return None
    routed = _routed_agent_path(scope.get("path", ""))
    if routed is None:
        return None
    name, remaining = routed
    agent = manager.get_agent(name)
    if agent is None:
        return name
    scope["path"] = "/" + remaining
    scope["raw_path"] = scope["path"].encode("utf-8")
    scope.setdefault("state", {})["agent"] = agent
    return None


class MultiAgentAgentRoutingMiddleware:
    """Strip /api/agents/{name}/ prefix + attach the resolved agent to scope.

    Works for both HTTP and WebSocket. For 404 (unknown agent) HTTP
    requests we synthesize a JSON 404; for WebSocket we close with
    code=4404 — close codes 4xxx are the application-defined range.
    """

    def __init__(self, asgi_app):
        self.app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        missing = _route_agent_scope(scope)
        if missing is not None:
            if scope["type"] == "http":
                response = _agent_not_found_response(
                    missing, correlation_id=scope.get("state", {}).get("correlation_id"),
                )
                return await response(scope, receive, send)
            await send({"type": "websocket.close", "code": 4404, "reason": "agent not found"})
            return
        await self.app(scope, receive, send)


app.add_middleware(MultiAgentAgentRoutingMiddleware)


# Rate limiting
app.state.limiter = limiter


def canonical_rate_limit_exceeded_handler(
    request: Request,
    exc: RateLimitExceeded,
) -> Response:
    """Return a typed 429 while retaining SlowAPI's rate-limit headers."""
    response = api_error_response(
        status_code=429,
        code="rate_limit_exceeded",
        message=f"Rate limit exceeded: {exc.detail}",
        correlation_id=getattr(request.state, "correlation_id", None),
    )
    return request.app.state.limiter._inject_headers(
        response,
        request.state.view_rate_limit,
    )


app.add_exception_handler(RateLimitExceeded, canonical_rate_limit_exceeded_handler)


class CanonicalCORSMiddleware(CORSMiddleware):
    """Keep rejected preflights on the public API error contract.

    Starlette answers preflight requests inside ``CORSMiddleware`` without
    entering the inner request-context middleware.  Its stock rejection is a
    plain-text 400 with no support ID, so normalize only that response here
    while retaining the CORS headers Starlette already calculated.
    """

    def preflight_response(self, request_headers):
        response = super().preflight_response(request_headers)
        if response.status_code < 400:
            return response

        headers = {
            key: value
            for key, value in response.headers.items()
            if key.lower() not in {"content-length", "content-type"}
        }
        return api_error_response(
            status_code=400,
            code="cors_preflight_rejected",
            message="CORS preflight request rejected.",
            headers=headers,
            correlation_id=resolve_correlation_id(
                request_headers.get("X-Correlation-ID"),
                use_context=False,
            ),
        )

# Mount static files (disabled when running behind Kestrel Host)
SERVE_UI = os.environ.get("KESTREL_SERVE_UI", "true").lower() == "true"
# server.py now lives inside the package (kestrel_sovereign/server.py), so
# the static dir is a sibling — not under another kestrel_sovereign/ subdir.
STATIC_DIR = Path(__file__).parent / "static"
if SERVE_UI:
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.mount("/js", StaticFiles(directory=str(STATIC_DIR / "js")), name="js")
    app.mount("/shared", StaticFiles(directory=str(STATIC_DIR / "shared")), name="shared")
    app.mount("/utils", StaticFiles(directory=str(STATIC_DIR / "utils")), name="utils")

# Include core routers (always present, not feature-gated)
from kestrel_sovereign.endpoints import (
    agent_router,
    commands_router,
    conversations_router,
    database_router,
    features_router,
    files_router,
    github_router,
    hold_router,
    host_releases_router,
    host_stop_router,
    mcp_oauth_public_router,
    mcp_server_consent_router,
    memories_router,
    metrics_router,
    models_router,
    observability_router,
    saved_items_router,
    security_router,
    sovereignty_router,
    task_inbox_router,
    ui_router,
)
from kestrel_sovereign.endpoints.auth_oauth import oauth, register_oauth
from kestrel_sovereign.endpoints.auth_oauth import router as auth_oauth_router
from kestrel_sovereign.endpoints.rasa_shim import router as rasa_shim_router

app.include_router(auth_oauth_router)
register_oauth(app)

# Canonical mount under /api/* (see #871). The deprecated /agent/* prefix
# is rewritten to /api/agent/* by a middleware below — we don't double-mount
# the router because that would defeat OpenAPI / route-inventory tooling.
app.include_router(agent_router)
app.include_router(task_inbox_router)
app.include_router(conversations_router)
app.include_router(memories_router)
app.include_router(sovereignty_router)
app.include_router(database_router)
app.include_router(models_router)
app.include_router(commands_router)
app.include_router(files_router)
app.include_router(security_router)
app.include_router(saved_items_router)
app.include_router(metrics_router)
app.include_router(observability_router)
app.include_router(features_router)
app.include_router(ui_router)
app.include_router(rasa_shim_router)
app.include_router(github_router)
app.include_router(host_stop_router)
app.include_router(host_releases_router)
app.include_router(mcp_oauth_public_router)
app.include_router(mcp_server_consent_router)
app.include_router(hold_router)


# Regex for multi-agent path routing: /api/agents/{name}/{remaining_path}
_AGENT_PATH_RE = re.compile(r"^/api/agents/([^/]+)/(.+)$")

# #871 — first-hit dedupe state for the deprecated /agent/* prefix shim.
# The middleware itself is registered at the end of this file so it runs
# OUTERMOST (Starlette runs middleware in reverse registration order); this
# is critical so the path rewrite happens BEFORE auth sees the request.
_DEPRECATED_AGENT_PREFIX_SEEN: set[tuple[str, str]] = set()


async def logging_context_middleware(request: Request, call_next):
    """Set request-scoped logging context (correlation ID, session ID, agent name).

    This middleware is registered explicitly after ``auth_middleware`` below.
    Starlette processes middleware in reverse order of addition, so correlation
    context exists before authentication and is cleaned up after the response.
    """
    # Preserve caller correlation only when it is safe for response headers,
    # logs, and support UI. Invalid/untrusted values receive a fresh ID.
    cid = resolve_correlation_id(
        request.headers.get("X-Correlation-ID"),
        use_context=False,
    )
    token_cid = correlation_id_var.set(cid)
    request.state.correlation_id = cid

    # Session ID from query params or headers (if available)
    sid = request.query_params.get("session_id") or request.headers.get("X-Session-ID")
    token_sid = session_id_var.set(sid) if sid else None

    # Agent name from app state (if initialized)
    agent = getattr(request.app.state, "agent", None)
    aname = getattr(agent, "name", None) if agent else None
    token_aname = agent_name_var.set(aname) if aname else None

    try:
        response = await call_next(request)
        response.headers["X-Correlation-ID"] = cid
        return response
    finally:
        correlation_id_var.reset(token_cid)
        if token_sid is not None:
            session_id_var.reset(token_sid)
        if token_aname is not None:
            agent_name_var.reset(token_aname)


@app.middleware("http")
async def request_metrics_middleware(request: Request, call_next):
    """Record Prometheus request count and latency metrics."""
    from kestrel_sdk.metrics import (
        PROMETHEUS_AVAILABLE,
        REQUEST_COUNT,
        REQUEST_DURATION,
    )
    if not PROMETHEUS_AVAILABLE:
        return await call_next(request)

    import time as _time
    start = _time.monotonic()
    response = await call_next(request)
    duration = _time.monotonic() - start

    # Use the matched template, never private IDs/publication keys from the
    # request target. Unmatched paths also share one bounded, content-free label.
    path = getattr(request.scope.get("route"), "path", None) or "/unmatched"
    method = request.method
    status = str(response.status_code)

    REQUEST_COUNT.labels(method=method, path=path, status=status).inc()
    REQUEST_DURATION.labels(method=method, path=path).observe(duration)
    return response


@app.middleware("http")
async def static_cache_control(request: Request, call_next):
    """Prevent browser caching of JS/CSS files during development."""
    response = await call_next(request)
    path = request.url.path
    if path.endswith((".js", ".css")):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


@app.middleware("http")
async def agent_routing_middleware(request: Request, call_next):
    """HTTP composition of the same routing rule used by the ASGI middleware."""
    missing = _route_agent_scope(request.scope)
    if missing is not None:
        return _agent_not_found_response(missing,
            correlation_id=getattr(request.state, "correlation_id", None))
    return await call_next(request)


from kestrel_sovereign.security.request_auth import InteractiveAuthenticationLifetimeMiddleware

app.add_middleware(InteractiveAuthenticationLifetimeMiddleware)


#: The operations a delegated operator key may perform over HTTP, after the
#: host strips an agent prefix (#4613): talk to that one agent, read its
#: history, and check its email settlement warning. ``kestrel ask`` uses ``GET /api/agent/info`` and
#: ``POST /api/agent/invoke``. Inside a turn it opens, the key acts with the
#: Sovereign's standing on that agent; everything else over HTTP refuses it,
#: other methods on these paths included. An operation is open to it only by
#: being listed here.
DELEGATED_KEY_OPERATIONS = frozenset({
    ("GET", "/api/agent/info"),
    ("POST", "/api/agent/invoke"),
    ("POST", "/api/agent/stream"),
    ("POST", "/api/agent/stop"),
    ("GET", "/health/detailed"),
})
#: Read-only history: ``GET`` on these paths and on any path beneath them.
DELEGATED_KEY_HISTORY_ROUTES = ("/api/conversations", "/api/sessions")


def _delegated_key_operation(method: str, path: str) -> bool:
    if (method, path) in DELEGATED_KEY_OPERATIONS:
        return True
    return method == "GET" and any(
        path == route or path.startswith(route + "/") for route in DELEGATED_KEY_HISTORY_ROUTES
    )


def _delegated_key_agent(request: Request):
    """The one agent a delegated key's request reaches, or ``None``.

    It is the agent the host will route the request to, and only for an
    operation in :data:`DELEGATED_KEY_OPERATIONS` or
    :data:`DELEGATED_KEY_HISTORY_ROUTES`.
    """
    app_state = request.app.state
    manager = getattr(app_state, "agent_manager", None)
    path = request.scope["path"]
    routed = _routed_agent_path(path) if manager is not None else None
    if routed is not None:
        name, remainder = routed
        path = "/" + remainder
    if not _delegated_key_operation(request.method, path):
        return None
    if routed is not None:
        return manager.get_agent(routed[0])
    agent = getattr(request.state, "agent", None)
    if path == "/health/detailed" and manager is not None:
        return agent  # Only a routed or already pinned agent is eligible on a fleet host.
    return agent if agent is not None else getattr(app_state, "agent", None)


async def _authenticate_operator_key(
    request: Request, presented: str, expected: str, *, allow_delegated: bool = True
):
    from kestrel_sovereign.auth import CallerContext
    from kestrel_sovereign.security.sovereign_key import api_key_fingerprint, sovereign_key_fingerprints
    from kestrel_sovereign.verified_senders import (
        SenderIdentityResolver,
        host_record_delegates_sovereign_key,
    )

    if secrets.compare_digest(presented.encode("utf-8"), expected.encode("utf-8")):
        if await asyncio.to_thread(host_record_delegates_sovereign_key, expected):
            return None
        return CallerContext.sovereign(credential=presented)
    fingerprint = api_key_fingerprint(presented)
    if not allow_delegated or fingerprint in sovereign_key_fingerprints(expected):
        return None
    agent = _delegated_key_agent(request)
    resolver = getattr(agent, "sender_identity_resolver", None)
    if not isinstance(resolver, SenderIdentityResolver):
        return None
    principal = await resolver.api_key_principal(fingerprint, await resolver.refresh())
    if principal is None:
        return None
    # Every managed peer holds the fleet's transport key, so it can never be
    # one principal's key. Read only once a record has named a principal for
    # this key: reading it may create the host's key file.
    if fingerprint == api_key_fingerprint(ensure_a2a_transport_key()):
        logger.warning(
            "The sender identity record lists the host's A2A transport key under "
            "principal %s. Every managed peer holds that key; it is refused.",
            principal,
        )
        return None
    # Reading the marker awaited storage. Pin the recipient before dispatch
    # and refuse if the route was rebound while admission was in flight.
    if _route_agent_scope(request.scope) is not None:
        return None
    if _delegated_key_agent(request) is not agent:
        return None
    request.state.agent = agent
    return CallerContext.delegated_operator(principal, fingerprint)


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    """Global authentication middleware.

    Accepts authentication via:
    1. API key (X-API-Key header, Bearer token, or query param) — for programmatic access
    2. OAuth session cookie — for browser access via Google sign-in
    """
    # Only the minimal readiness probe is public. Detailed health exposes
    # provider/model routing, disk capacity, agent state, and backend failure
    # messages, so it must pass the same API-key/OAuth checks as operator APIs
    # (#137, #2611).
    public_paths = [
        "/health",
        "/favicon.ico",
        "/api/auth/key",
        "/metrics",
        "/webhooks/github-app",
        "/oauth/mcp/callback",
        "/oauth/mcp/client-metadata.json",
    ]
    auth_paths = ["/auth/login", "/auth/callback", "/auth/logout", "/auth/token"]
    # `/api/github/` was previously here — that exempted the GitHub-API
    # proxy at server.py:498 from auth, which let any unauthenticated
    # caller spend the server's GITHUB_TOKEN. Removed per the post-launch
    # review (2026-05-06). The proxy now requires API key or OAuth session
    # like every other /api/ endpoint.
    static_prefixes = ["/static", "/js/", "/shared/", "/utils/", "/api/ui/"]

    transport_only_process = is_a2a_transport_only_process()
    # Native SDK routes authenticate the signed principal and recipient policy
    # inside their shared handler. This lane must precede operator credentials:
    # an added API key cannot promote a peer call to sovereign authority.
    native_kind = _native_route_kind(request.scope)
    if native_kind == "card":
        return await call_next(request)
    if native_kind == "peer":
        from kestrel_sovereign.auth import CallerContext

        request.state.caller = CallerContext.a2a_transport()
        return await call_next(request)
    if native_kind == "mcp":
        from kestrel_sovereign.auth import CallerContext

        if transport_only_process:
            return api_error_response(status_code=404, code="not_found", message="Not found")
        request.state.caller = CallerContext.mcp_transport()
        return await call_next(request)
    if request.url.path in public_paths or is_mcp_oauth_issuer_callback(request.url.path):
        return await call_next(request)
    if request.url.path in auth_paths:
        if transport_only_process:
            return api_error_response(
                status_code=404,
                code="not_found",
                message="Not found",
            )
        return await call_next(request)
    # Webhooks authenticate themselves (HMAC, bearer, etc.) — bypass API key auth.
    # Matches the bare /webhooks/{name} AND the per-agent
    # /api/agents/{id}/webhooks/{name} form (WEBHOOK_PATH_RE) so an external,
    # keyless caller can reach a specific agent's webhook (#2091/P3, #2382).
    if WEBHOOK_PATH_RE.match(request.url.path):
        return await call_next(request)
    if request.method == "OPTIONS":
        return await call_next(request)
    if SERVE_UI and any(request.url.path.startswith(p) for p in static_prefixes):
        return await call_next(request)
    # Out-of-tree feature UI assets are mounted at /features/{name}/static/ (#2043)
    # and loaded by raw browser mechanisms (<link href=...> / await import(mod))
    # that can't attach the X-API-Key header. Bypass auth for those static mounts,
    # matched narrowly as /features/{slug}/static/ so /features/ API routes (if any)
    # stay protected.
    #
    # NOT gated on SERVE_UI (unlike the core /static exemption above): the feature
    # asset mounts are installed unconditionally by _mount_feature_ui_assets(), so
    # they exist even on a host-managed agent (which runs with KESTREL_SERVE_UI=
    # false). In multi-agent host mode the browser's pinned import() reaches the
    # agent via the host's /api/agents/{id}/... proxy; the host bypasses its own
    # auth for these paths (FEATURE_STATIC_ASSET_RE) and forwards no key, so a
    # SERVE_UI gate here would 401 the header-less import() on every host agent.
    if FEATURE_STATIC_ASSET_RE.match(request.url.path):
        return await call_next(request)
    # Host-feature UI static assets (host-scoped surface, #2293/#2382) are loaded
    # header-less too — bypass API-key auth, matched narrowly so host-feature
    # *API* routes stay protected.
    from kestrel_sovereign.host_features import HOST_FEATURE_STATIC_ASSET_RE
    if HOST_FEATURE_STATIC_ASSET_RE.match(request.url.path):
        return await call_next(request)

    # Phoenix dynamic-import chunks request root-absolute /assets/… (outside the
    # /phoenix cookie scope). The handler is a pure 307 redirect back under
    # /phoenix — no data served — so it is safe header-less; the redirect target
    # still enforces the embed-cookie auth at the proxy. GET/HEAD only.
    if request.method in ("GET", "HEAD") and request.url.path.startswith("/assets/"):
        return await call_next(request)

    # Phoenix reverse-proxy embed auth (issue #2570). The console mints a
    # short-lived, signed, HttpOnly cookie (scoped to /phoenix) via
    # POST /api/host/phoenix/session — which itself requires standard host auth —
    # then loads the iframe. The browser can attach that cookie but not the
    # X-API-Key header. Accept it here IN ADDITION to the standard checks below,
    # and ONLY for /phoenix paths, so it never widens auth for any other route.
    # A logged-in console (session cookie / API key) can also reach /phoenix via
    # the standard path, so absence of the embed cookie just falls through.
    if request.url.path == "/phoenix" or request.url.path.startswith("/phoenix/"):
        from kestrel_sovereign.auth import AuthMethod, CallerContext
        from kestrel_sovereign.phoenix_supervisor import verify_embed_cookie

        if verify_embed_cookie(request, _SESSION_SECRET):
            request.state.caller = CallerContext.sovereign(AuthMethod.API_KEY)
            return await call_next(request)

    # Automatic peers authenticate on a separate, route-limited lane. The
    # discriminator is evaluated before the sovereign key and never falls
    # through: adding both headers cannot promote peer transport to operator
    # authority. Signed envelopes inside the admitted task routes establish
    # the actual creator/recipient principal.
    transport_credential = request.headers.get(A2A_TRANSPORT_KEY_HEADER)
    if transport_credential is not None:
        from kestrel_sovereign.auth import CallerContext

        expected_transport = ensure_a2a_transport_key()
        if not secrets.compare_digest(
            transport_credential.encode("utf-8"),
            expected_transport.encode("utf-8"),
        ):
            return api_error_response(
                status_code=401,
                code="authentication_required",
                message="Invalid or missing A2A transport key",
            )
        if not is_peer_directory_request(request.method, request.url.path):
            return api_error_response(
                status_code=403,
                code="a2a_transport_scope_denied",
                message="A2A transport is not authorized for this route",
            )
        request.state.caller = CallerContext.a2a_transport()
        return await call_next(request)

    # A host-managed child is a peer transport endpoint, never an operator
    # authority domain. Do not call ``get_api_key`` here: an empty child
    # sentinel would otherwise mint a fresh sovereign key, and localhost
    # bootstrap or child code could recover it. Standalone launches set this
    # marker false and retain their normal API-key/OAuth surfaces.
    if transport_only_process:
        return api_error_response(
            status_code=401,
            code="authentication_required",
            message="Managed peer processes accept only A2A transport",
        )

    # Credential evaluation only happens inside this try. Dispatch of an
    # authenticated (or deliberately unauthenticated) request stays OUTSIDE
    # it, so an unhandled downstream application fault keeps FastAPI's
    # 500 semantics instead of masquerading as a 401 (#2490).
    from kestrel_sovereign.auth import AuthMethod, CallerContext

    caller = None
    unauthenticated_root_dispatch = False
    try:
        expected_key = get_api_key()

        # Check X-API-Key header
        api_key_header = request.headers.get(API_KEY_NAME)
        if api_key_header:
            caller = await _authenticate_operator_key(request, api_key_header, expected_key)

        # Check Bearer token (API key OR JWT)
        if caller is None:
            auth_header = request.headers.get("Authorization")
            if auth_header and auth_header.startswith("Bearer "):
                token = auth_header[7:]
                # First try: API key match
                if token:
                    caller = await _authenticate_operator_key(request, token, expected_key)
                if caller is None:
                    # Second try: JWT token
                    try:
                        from kestrel_sovereign.endpoints.auth_oauth import _verify_jwt
                        jwt_payload = _verify_jwt(token)
                        if jwt_payload:
                            caller = CallerContext.authenticated(
                                identity=jwt_payload.get("sub", "unknown"),
                                auth_method=AuthMethod.JWT,
                            )
                    except Exception:
                        pass

        # Check query parameter for SSE endpoints only (EventSource can't send headers)
        # Restricted to SSE_PATHS to avoid leaking keys in URL logs on other endpoints.
        # Use scope["path"] rather than request.url.path: the deprecated_agent_prefix_compat
        # middleware rewrites scope["path"] before auth runs, but request.url caches the
        # original path if it was accessed earlier in the same middleware call chain.
        if caller is None:
            api_key_query = request.query_params.get("api_key")
            _scope_path = request.scope.get("path", request.url.path)
            # Browser-rendered images (an <img> can't set headers) need the same
            # query-param auth as SSE: the channel pairing-QR endpoint is fetched by
            # `<img src=...>` from the chat. Matched narrowly by suffix so the
            # query-key path doesn't widen to arbitrary endpoints (#1825).
            _query_key_ok = any(
                _scope_path == p or _scope_path.endswith(p) for p in SSE_PATHS
            ) or _scope_path.endswith("/link-qr.png")
            if api_key_query and _query_key_ok:
                caller = await _authenticate_operator_key(
                    request, api_key_query, expected_key, allow_delegated=False,
                )

        # Check OAuth session cookie
        if caller is None:
            user_email = request.session.get("user_email") if hasattr(request, "session") else None
            if user_email:
                # CSRF: a cookie-authed state-changing request to a host-feature
                # endpoint must present a matching double-submit token. API-key /
                # bearer callers (handled above) are exempt — not CSRF-susceptible.
                # Scoped to host-feature paths so per-agent routes stay unchanged
                # (#2293/#2382).
                csrf_error = _enforce_host_csrf(request)
                if csrf_error is not None:
                    return csrf_error
                caller = CallerContext.authenticated(
                    identity=user_email,
                    auth_method=AuthMethod.OAUTH_SESSION,
                )

        # No valid auth — for the root page in a browser:
        if caller is None and request.url.path == "/" and SERVE_UI:
            accept = request.headers.get("accept", "")
            if "text/html" in accept:
                if _oauth_required() and "google" in oauth._clients:
                    return RedirectResponse(url="/auth/login", status_code=302)
                unauthenticated_root_dispatch = True

    except Exception as exc:
        logger.error("Auth error (%s)", type(exc).__name__)
        return api_error_response(
            status_code=401,
            code="authentication_failed",
            message="Authentication failed",
        )

    if caller is not None:
        request.state.caller = caller
        if caller.auth_method is AuthMethod.API_KEY:
            from kestrel_sovereign.storage.turn_provenance import request_session_principal_scope
            from kestrel_sovereign.verified_senders.resolution import api_key_sender

            sender = api_key_sender(caller)
            with request_session_principal_scope(sender.principal if sender else None):
                return await call_next(request)
        return await call_next(request)
    if unauthenticated_root_dispatch:
        return await call_next(request)
    return api_error_response(
        status_code=401,
        code="authentication_required",
        message="Invalid or missing API Key",
    )


# Register correlation/logging context AFTER auth so it executes OUTSIDE auth.
# Middleware-returned 401s therefore share the same request correlation ID as
# route/handler errors and receive the response header decoration as well.
app.middleware("http")(logging_context_middleware)


# Session middleware must be added AFTER auth_middleware so it's outermost
# (Starlette processes middleware in reverse order of addition)
from kestrel_sovereign.security.request_auth import AuthenticatedSessionMiddleware as SessionMiddleware


def _get_session_secret() -> str:
    """Return the session signing secret.

    Priority:
        1. KESTREL_SESSION_SECRET env var (explicit session secret)
        2. KESTREL_API_KEY env var (shared API key as fallback)
        3. Random ephemeral secret (sessions won't survive restarts)

    Note: Starlette's SessionMiddleware already sets the httponly flag on
    session cookies, so JavaScript cannot access them.
    """
    secret = os.environ.get("KESTREL_SESSION_SECRET") or os.environ.get("KESTREL_API_KEY")
    if not secret:
        secret = secrets.token_urlsafe(32)
        logger.warning(
            "No KESTREL_SESSION_SECRET set — using random ephemeral secret "
            "(sessions won't survive restarts)"
        )
    return secret


# Captured once so the Phoenix embed cookie (issue #2570) is signed and verified
# with the SAME secret the session cookie uses — recomputing would return a fresh
# random value on the ephemeral-secret path and break verification.
_SESSION_SECRET = _get_session_secret()

app.add_middleware(
    SessionMiddleware,
    secret_key=_SESSION_SECRET,
    session_cookie="kestrel_session",
    max_age=7 * 24 * 3600,  # 7 days
    same_site="lax",
    https_only=os.environ.get("KESTREL_ENV", "development") == "production",
)


# FastAPI installs ServerErrorMiddleware outside all user middleware. Without
# this inner boundary, its 500 response bypasses CORSMiddleware and a
# cross-origin console cannot read either the canonical envelope or support ID.
# Register this after SessionMiddleware and before CORSMiddleware so CORS wraps
# every response produced here while this boundary still covers session, auth,
# routing, and endpoint failures.
@app.middleware("http")
async def canonical_unhandled_error_middleware(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as exc:
        return await api_unhandled_exception_handler(request, exc)


# CORS middleware — added last so it runs outermost (before auth/session).
# Origins from KESTREL_CORS_ORIGINS (comma-separated) or built-in defaults;
# build_cors_origins() rejects a wildcard since credentialed CORS is on.
from kestrel_sovereign.config import build_cors_origins

CORS_ORIGINS = build_cors_origins()
app.add_middleware(
    CanonicalCORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=[
        "Content-Type",
        "Authorization",
        "X-API-Key",
        "X-Correlation-ID",
        "X-CSRF-Token",
        "X-Kestrel-Allow-Destructive",
    ],
    expose_headers=[
        "X-Correlation-ID",
        "X-Request-ID",
        "X-Session-ID",
    ],
)


# #871 — Registered LAST so it wraps everything else. Starlette runs
# middleware in reverse registration order, so this is the OUTERMOST
# middleware: it sees /agent/* before auth, rewrites the scope to the
# canonical /api/agent/*, dispatches the rest of the stack, and decorates
# the response with RFC 8594 Deprecation/Sunset/Link headers. Drop this
# shim alongside the back-compat support window.
@app.middleware("http")
async def deprecated_agent_prefix_compat(request: Request, call_next):
    path = request.url.path
    if path.startswith("/agent/") or path == "/agent":
        rewritten = "/api" + path  # /agent/foo -> /api/agent/foo
        client = request.headers.get("user-agent", "?")
        key = (path, client)
        if key not in _DEPRECATED_AGENT_PREFIX_SEEN:
            _DEPRECATED_AGENT_PREFIX_SEEN.add(key)
            logger.warning(
                "deprecated /agent/* prefix used: path=%s ua=%s — migrate to %s (#871)",
                path,
                client,
                rewritten,
            )
        request.scope["path"] = rewritten
        request.scope["raw_path"] = rewritten.encode("utf-8")
        response = await call_next(request)
        response.headers["Deprecation"] = "true"
        response.headers["Sunset"] = "next-release"
        response.headers["Link"] = f'<{rewritten}>; rel="successor-version"'
        return response
    return await call_next(request)


# Keep private capability authority through the real send, outside all of the
# BaseHTTPMiddleware queues above. Feature routers alone cannot own delivery.
from kestrel_sovereign.mcp_server.http import NativeMCPHostMiddleware
from kestrel_sovereign.security.access_log import (
    SensitiveQueryStringRedactionMiddleware,
)
from kestrel_sovereign.security.private_delivery import PrivateDeliveryMiddleware

app.add_middleware(NativeMCPHostMiddleware)
# Redact escaped native admission failures before ServerErrorMiddleware emits
# its fallback response, as well as successful responses at the send seam.
app.add_middleware(SensitiveQueryStringRedactionMiddleware)
app.add_middleware(PrivateDeliveryMiddleware)


if SERVE_UI:
    @app.get("/", response_class=HTMLResponse)
    async def read_root(request: Request):
        """Serve the main web UI."""
        try:
            with open(STATIC_DIR / "index.html", encoding="utf-8") as f:
                html = f.read()
        except FileNotFoundError:
            logger.error(f"{STATIC_DIR / 'index.html'} not found.")
            raise HTTPException(status_code=404, detail="Index file not found.")

        # #2041: seed window.KESTREL_UI_CONFIG.featureCapabilities before the
        # module scripts load so the capability set is known before app.js runs
        # feature registrations / nav gating. Only possible when a single agent
        # is resolvable here; in multi-agent host mode no agent is selected at
        # render, so seed `multiAgentHost` instead — app.js then skips the
        # un-prefixed boot fetches of /api/ui/capabilities and
        # /api/ui/contributions (which would 503 "Agent not initialized") and
        # lets selectAgent() run both once routing is pinned (#2048).
        agent = getattr(request.state, "agent", None) or getattr(
            request.app.state, "agent", None
        )
        if "</head>" in html:
            script = None
            if agent is not None:
                from kestrel_sovereign.ui_capabilities import render_ui_config_script

                script = render_ui_config_script(agent)
            elif getattr(request.app.state, "agent_manager", None) is not None:
                from kestrel_sovereign.ui_capabilities import (
                    render_multi_agent_host_config_script,
                )

                script = render_multi_agent_host_config_script()
            if script:
                html = html.replace("</head>", f"{script}\n</head>", 1)

        return HTMLResponse(content=html, status_code=200)


@app.get("/api/auth/key")
@limiter.limit("5/minute")
async def get_bootstrap_key(request: Request):
    """Return API key for initial frontend setup (localhost / Docker gateway only)."""
    # A same-host managed peer is indistinguishable from a browser by source
    # address: both reach this endpoint over loopback. Once this process owns a
    # fleet, localhost therefore is not an authority boundary and the host key
    # must be provisioned out of band instead of returned by a public route.
    if not _bootstrap_key_enabled() or _is_fleet_host(request.app):
        raise HTTPException(status_code=404, detail="API key bootstrap endpoint is disabled")

    # Narrowed from the whole 172.16.0.0/12 bridge range to loopback + the
    # Docker gateway (+ explicit KESTREL_BOOTSTRAP_ALLOWED_HOSTS) so a sibling
    # container can't fetch sovereign credentials (#1724).
    client_host = request.client.host if request.client else None
    if not is_bootstrap_host_allowed(client_host):
        logger.warning(f"Auth key request from non-allowed host: {client_host}")
        raise HTTPException(status_code=403, detail="API key bootstrap only accessible from localhost")
    # A forwarded request did not originate on this host, whatever client host
    # the server made of its forwarding headers (#3905).
    forwarding_headers = forwarding_header_names(request.headers.keys())
    if forwarding_headers:
        logger.warning(
            "Auth key request from %s carries forwarding headers %s; refused",
            client_host,
            ", ".join(forwarding_headers),
        )
        raise HTTPException(status_code=403, detail="API key bootstrap only accessible from localhost")
    # A site whose name resolves to loopback reaches this route from loopback
    # with no forwarding headers. Its requests still carry its own name, so
    # the request must also name this host.
    if not is_bootstrap_authority_allowed(request.headers.getlist("host")):
        logger.warning(
            "Auth key request from %s names host %r; refused",
            client_host,
            request.headers.getlist("host"),
        )
        raise HTTPException(status_code=403, detail="API key bootstrap only accessible from localhost")
    if not is_bootstrap_origin_allowed(request.headers.getlist("origin")):
        logger.warning(
            "Auth key request from %s carries origin %r; refused",
            client_host,
            request.headers.getlist("origin"),
        )
        raise HTTPException(status_code=403, detail="API key bootstrap only accessible from localhost")

    response = {
        "key": get_api_key(),
        "header": API_KEY_NAME,
        "usage": "Include as 'X-API-Key' header or 'Authorization: Bearer <key>'"
    }
    # The public half is exposed only to the explicitly isolated Kite test
    # process.  Ordinary bootstrap callers never learn about the evidence
    # seam, and the signing module refuses to initialize without its private
    # test-home trust anchor.
    agent = getattr(app.state, "agent", None)
    if agent is None:
        manager = getattr(app.state, "agent_manager", None)
        getter = getattr(manager, "get_agent", None)
        agent = getter("kite") if callable(getter) else None
    if (
        bool(getattr(agent, "is_test_instance", False))
        and os.environ.get("KESTREL_KITE_RELEASE_EVIDENCE", "").strip().lower()
        in {"1", "true", "yes", "on"}
    ):
        from kestrel_sovereign.knowledge.kite_evidence_signing import (
            kite_evidence_public_key,
        )

        response["kite_evidence_public_key"] = kite_evidence_public_key()
    return response


async def _missing_required_a2a_cards(app: FastAPI, manager) -> list[str]:
    from kestrel_sdk.native_a2a.utils.errors import InvalidParamsError
    from starlette.exceptions import HTTPException as StarletteHTTPException

    from kestrel_sovereign.a2a.push_service import PushServiceUnavailable
    from kestrel_sovereign.storage.db.interface import DatabaseError

    required = getattr(app.state, "required_a2a_card_keys", frozenset())
    if not required:
        return []
    agents = manager.list_agents() if manager is not None else {}
    missing = []
    for key in sorted(required):
        publication = getattr(agents.get(key), "_native_a2a_publication", None)
        if publication is not None and publication.routing_key == key:
            try:
                await publication.get_card()
            except (StarletteHTTPException, ValueError, DatabaseError, InvalidParamsError, PushServiceUnavailable) as error:
                if is_execution_control_error(error):
                    raise
            else:
                continue
        missing.append(key)
    return missing


# The public /health reads the required A2A cards' verdict through this cache
# (#4527). Each card read takes a lifecycle lease, runs a custody check and
# reads the agent's public profile; an unauthenticated caller must not be able
# to make the server do that on every request, and a card read that hangs must
# not hold a readiness probe. The authenticated /health/detailed reads live.
_A2A_CARD_VERDICT_TTL_S = 5.0
_A2A_CARD_VERDICT_DEADLINE_S = 2.0


@dataclass(frozen=True)
class _A2ACardVerdict:
    key: tuple
    missing: tuple[str, ...]
    checked_at: float


async def _cached_missing_required_a2a_cards(app: FastAPI, manager) -> list[str]:
    """``_missing_required_a2a_cards`` read at most once per TTL, under a deadline.

    The verdict is keyed by the required keys and the exact publication each
    one resolves to, so registering, replacing or withdrawing an agent is seen
    at once; a change behind a publication is seen within the TTL. One caller
    reads while the others wait for its verdict. A read that misses the
    deadline is cancelled, like a database-bound health check, and the probe
    fails closed: every required card counts as missing until the next read.
    """
    import time as _time

    required: frozenset[str] = getattr(
        app.state, "required_a2a_card_keys", frozenset()
    )
    if not required:
        return []
    agents = manager.list_agents() if manager is not None else {}
    key = tuple(
        (name, id(getattr(agents.get(name), "_native_a2a_publication", None)))
        for name in sorted(required)
    )

    def fresh() -> _A2ACardVerdict | None:
        verdict = getattr(app.state, "a2a_card_verdict", None)
        if (
            isinstance(verdict, _A2ACardVerdict)
            and verdict.key == key
            and _time.monotonic() - verdict.checked_at < _A2A_CARD_VERDICT_TTL_S
        ):
            return verdict
        return None

    verdict = fresh()
    if verdict is not None:
        return list(verdict.missing)
    # One lock per running loop: an asyncio.Lock binds to the loop it first
    # waits on, and tests drive the module's app from several loops.
    loop = asyncio.get_running_loop()
    owner = getattr(app.state, "a2a_card_verdict_lock", None)
    if not (isinstance(owner, tuple) and owner[0] is loop):
        owner = app.state.a2a_card_verdict_lock = (loop, asyncio.Lock())
    lock = owner[1]
    reading = False
    deadline: asyncio.Timeout | None = None
    try:
        async with asyncio.timeout(_A2A_CARD_VERDICT_DEADLINE_S) as deadline:
            async with lock:
                verdict = fresh()
                if verdict is None:
                    reading = True
                    missing = await _missing_required_a2a_cards(app, manager)
                    verdict = _A2ACardVerdict(
                        key, tuple(missing), _time.monotonic()
                    )
                    app.state.a2a_card_verdict = verdict
    except TimeoutError as error:
        if (
            is_execution_control_error(error)
            or deadline is None
            or not deadline.expired()
        ):
            raise
        logger.warning(
            "Required A2A card check did not finish within %g seconds",
            _A2A_CARD_VERDICT_DEADLINE_S,
        )
        closed = tuple(sorted(required))
        if reading:
            app.state.a2a_card_verdict = _A2ACardVerdict(
                key, closed, _time.monotonic()
            )
        return list(closed)
    return list(verdict.missing)


@app.get("/health")
async def health_check(request: Request, response: Response):
    """Return a stable, public-safe readiness probe for load balancers.

    This endpoint deliberately exposes only aggregate readiness and whether a
    runtime initialized. Operator diagnostics belong on the authenticated
    ``/health/detailed`` endpoint; never add agent names, provider/model data,
    failure records, reachability, exception strings, paths, or capacities to
    this response.
    """
    if revision := os.environ.get("K_REVISION"):
        from kestrel_sovereign.features.deploy.providers._health import CLOUD_RUN_REVISION_HEADER

        response.headers[CLOUD_RUN_REVISION_HEADER] = revision
    startup_error = getattr(request.app.state, "startup_error", None)
    agent = getattr(request.state, 'agent', None) or getattr(request.app.state, 'agent', None)
    mandatory_failures = getattr(
        request.app.state,
        "mandatory_feature_failures",
        [],
    )
    identity_failures = getattr(
        request.app.state,
        "identity_readiness_failures",
        [],
    )
    manager = getattr(request.app.state, 'agent_manager', None)
    # A failed startup may retain an internal manager solely so teardown can
    # finish closing its agents. It is not routeable and cannot make readiness
    # pass merely because it still has loaded entries.
    if startup_error:
        return JSONResponse(
            status_code=503,
            headers=response.headers,
            content={"status": "unhealthy", "agent_initialized": False},
        )
    _latch_active_scheduler_runner_failures(request.app, agent, manager)
    scheduler_workers_available = _active_scheduler_workers_available(
        request.app, agent, manager
    )
    invocation_owners_healthy = _distributed_invocation_owners_healthy(
        agent, manager
    )
    scheduler_failures = _scheduler_readiness_failures(request.app)
    constitution_safe_mode = _constitution_safe_mode_records(agent, manager)
    any_initialized = bool(agent) or bool(manager and manager.list_agents())
    if (
        mandatory_failures
        or identity_failures
        or constitution_safe_mode
        or scheduler_failures
        or not scheduler_workers_available
        or not invocation_owners_healthy
        or await _cached_missing_required_a2a_cards(request.app, manager)
    ):
        return JSONResponse(
            status_code=503,
            headers=response.headers,
            content={
                # Do not reveal whether the cause is identity, a mandatory
                # feature, safe mode, or a pending constitutional audit.
                "status": "unhealthy",
                "agent_initialized": any_initialized,
            },
        )
    if agent:
        return {"status": "ok", "agent_initialized": True}
    # In multi-agent mode, check if any agents are loaded
    if any_initialized:
        return {
            "status": "ok",
            "agent_initialized": True,
        }
    return JSONResponse(
        status_code=503,
        headers=response.headers,
        content={
            "status": "unhealthy" if startup_error else "degraded",
            "agent_initialized": False,
        },
    )


async def _phoenix_tracing_status(app) -> dict:
    """Phoenix tracing status for /health/detailed (#2690).

    Surfaces whether the trace backend is enabled, whether this host's own
    collector is currently reachable (a port answered by any other process
    reports ``reachable: False``), whether anything exports to an OTLP
    endpoint (only an operator-set one, #4668), and — critically — *why* it
    is off when
    supervision setup failed
    (``phoenix_disabled_reason``). This makes a silent-off boot visible to
    operators instead of only manifesting as a mint 503 and dead embeds. Never
    raises: a probe error degrades to ``reachable: False``.
    """
    supervisor = getattr(app.state, "phoenix", None)
    disabled_reason = getattr(app.state, "phoenix_disabled_reason", None)
    reachable = False
    if supervisor is not None:
        try:
            reachable = await supervisor.is_reachable()
        except Exception:  # noqa: BLE001 - health must never crash on a probe
            reachable = False
        if reachable and disabled_reason is not None:
            # Phoenix recovered after a transient startup stall (e.g. a slow
            # first-boot schema build that outran the background budget) — clear
            # the now-stale disabled reason so health reflects live state (#2690).
            app.state.phoenix_disabled_reason = None
            disabled_reason = None
    return {
        "enabled": supervisor is not None,
        "reachable": reachable,
        "disabled_reason": disabled_reason,
        # Nothing exports to this host's own collector (#4668): only an
        # operator endpoint naming another collector does. The URL itself is
        # never shown.
        "otlp_export": _otlp_export_status(app),
    }


def _otlp_export_status(app) -> str:
    """Where this host's traces go, for ``/health/detailed``, without the URL."""
    from kestrel_sovereign.telemetry import otlp_endpoint_configured

    if otlp_endpoint_configured():
        return "operator-configured"
    if getattr(app.state, "phoenix_withheld_endpoint", ()):
        return (
            "off: withheld an endpoint naming this host's own Phoenix ports "
            "(#4668)"
        )
    return (
        "off: set OTEL_EXPORTER_OTLP_ENDPOINT to a collector other than this "
        "host's Phoenix to export (#4668)"
    )


def _with_host_feature_rejections(app_state, payload: dict) -> dict:
    """Fold HOST feature rejections into a detailed-health payload.

    Host features are not agent-scoped, so a refused one is invisible in every
    per-agent result. Recorded on the host context at startup, it would
    otherwise live only in boot logs while `/health/detailed` reported healthy
    over skipped host routes and services (#2951).
    """
    ctx = getattr(app_state, "host_context", None)
    rejections = tuple(
        getattr(ctx, "rejected_host_feature_contributions", ()) or ()
    )
    # Why the host store is missing, when it is. Reported beside the features
    # it took down rather than only in the boot log: every one of them reports
    # an empty result instead of an error, so the symptom never names the
    # cause and the cause is a scroll away (#3058).
    #
    # A STRING, checked, not coerced. `str()` of any object is truthy, so
    # coercing would turn a context whose attribute is absent-but-not-missing
    # -- a stand-in, a partially built object -- into a fabricated outage
    # report naming its repr. This surface exists to stop health lying; it
    # must not invent a failure to do it.
    raw_backend_error = getattr(ctx, "backend_error", "")
    backend_error = (
        raw_backend_error.strip() if isinstance(raw_backend_error, str) else ""
    )
    if not rejections and not backend_error:
        return payload
    merged = dict(payload)
    if rejections:
        merged["host_features_not_loaded"] = [
            {"feature": rejection.feature_name, "reason": rejection.reason}
            for rejection in rejections
        ]
    if backend_error:
        merged["host_backend_unavailable"] = backend_error
    if merged.get("status") == "healthy":
        merged["status"] = "degraded"
    if "overall_healthy" in merged:
        # Two fields, one fact. A monitor reading the boolean and a human
        # reading the string must not get different answers -- leaving
        # overall_healthy true beside a degraded status reproduces exactly the
        # silent-healthy report this fold exists to end (#3058).
        merged["overall_healthy"] = merged.get("status") == "healthy"
    return merged


def _with_contribution_rejections(agent, result: dict) -> dict:
    """Surface features that were REFUSED activation alongside health.

    A feature that did not load is a capability the operator believes the host
    has. Logging that at boot files it where nobody is looking by the time it
    matters; ``/health/detailed`` is where a missing capability has to be
    visible, or a silently-degraded host reads as a healthy one (#2951).

    Never reports ``healthy`` over a refused contribution — the host is running
    without something it was configured to have, which is the definition of
    degraded.

    Takes ONE agent, and its entries do not name it, because every response
    that uses it is already scoped to that agent. A host-level response is not:
    see :func:`_contribution_rejection_records`, which walks the fleet and
    names each one.
    """
    rejections = tuple(getattr(agent, "rejected_feature_contributions", ()) or ())
    if not rejections:
        return result
    merged = dict(result)   # copied: the health feature's cached dict is shared
    merged["features_not_loaded"] = [
        {"feature": rejection.feature_name, "reason": rejection.reason}
        for rejection in rejections
    ]
    if merged.get("status") == "healthy":
        merged["status"] = "degraded"
    return merged


def _contribution_rejection_records(agent, manager) -> list[dict]:
    """Refused feature contributions across the whole host, each naming its agent.

    The same singleton-then-fleet walk as
    :func:`_constitution_safe_mode_records`, and for the same reason: on a
    multi-agent host ``app.state.agent`` is ``None``, so anything that asks only
    the singleton reports nothing while the fleet is degraded. That is exactly
    what happened to the safe-mode branch of ``/health/detailed`` — it called
    the single-agent helper, which read through ``getattr`` and no-oped, and
    the fleet walk that carries these was never reached (#3079).

    Entries name their agent because a host-level list is not scoped to one:
    "some feature somewhere did not load" is not a diagnostic.
    """
    records: list[dict] = []
    seen: set[int] = set()

    def collect(name, candidate) -> None:
        if candidate is None or id(candidate) in seen:
            return
        seen.add(id(candidate))
        for rejection in getattr(candidate, "rejected_feature_contributions", ()) or ():
            records.append(
                {
                    "agent": name,
                    "feature": rejection.feature_name,
                    "reason": rejection.reason,
                }
            )

    collect(getattr(agent, "_agent_name", None) or "default", agent)
    if manager is not None:
        for name, managed_agent in manager.list_agents().items():
            collect(name, managed_agent)
    return records


def _agent_release_health_check(manager) -> dict | None:
    """What a fleet has not yet released, as one health check (#4328, C3).

    Warns while a release is held because a stopped agent's storage had not
    let go, while such storage is still retiring, and while any delegated
    refund obligation is unsettled; the obligations are the store's one
    programmatic read (every deferral reason with its count and oldest age,
    every operator_conflict_hold source tag, the (f) occurrences per pass).
    Fails while the obligation store cannot be read, or while a refund a
    restart stranded before its amount was fixed waits for an operator.
    """
    report = getattr(manager, "agent_release_health", None)
    if not callable(report):
        return None
    details = report()
    if not isinstance(details, dict):
        # Only a manager that reports its releases contributes the check.
        return None
    obligations = details.get("delegated_refund_obligations") or {}
    open_count = (
        obligations.get("open_obligations", 0) if isinstance(obligations, dict) else 0
    )
    releases = details.get("releases") or {}
    held = releases.get("held_releases") or [] if isinstance(releases, dict) else []
    retiring = releases.get("retiring_agents") or {} if isinstance(releases, dict) else {}
    stranded = details.get("stranded_deferred_obligations") or []
    unreadable = isinstance(obligations, dict) and "error" in obligations
    if unreadable or stranded:
        status, message = "fail", "Resources held for an operator"
    elif open_count or held or retiring:
        status, message = "warn", "Resources not yet released"
    else:
        status, message = "pass", "Every stopped agent's resources are released"
    return {
        "name": "agent_resource_releases",
        "status": status,
        "message": message,
        "duration_ms": 0.0,
        "details": details,
    }


async def _agent_detailed_health(agent) -> dict:
    """Detailed health for one agent, including any refused contributions."""
    from kestrel_sovereign.features.health.checks import without_legacy_settlement_references

    result = _with_contribution_rejections(
        agent, without_legacy_settlement_references(await _agent_health_result(agent))
    )
    owner_status = _distributed_invocation_owner_status(agent)
    # Fences that cancelled work are counted apart from fences of an idle
    # owner, so an idle lapse does not read as a cancelled turn (#4295).
    fence_counts = _distributed_invocation_owner_fence_counts(agent)
    if owner_status == OWNER_HEALTHY and fence_counts is None:
        return result
    merged = dict(result)
    checks = list(merged.get("checks", []))
    if owner_status == OWNER_SELF_FENCED:
        check_status = "fail"
        message = "Invocation owner lease was lost; replica is fenced"
        # Name the cause: a bare "fenced" cannot tell a transient
        # re-acquisition window from a Stop database that has been
        # unreachable for hours (#3337).
        reason = _distributed_invocation_owner_fence_reason(agent)
        merged.update({"status": "unhealthy", "overall_healthy": False})
    elif owner_status == OWNER_IDLE_HEARTBEAT_DOWN:
        # Not fenced: the owner admits, and the next admission restarts the
        # thread. A warning, never a readiness failure (#4295).
        check_status = "warn"
        message = (
            "Invocation owner heartbeat thread is not running while the owner "
            "is idle; admission restarts it"
        )
        reason = _distributed_invocation_owner_heartbeat_down_reason(agent)
        if merged.get("status") == "healthy":
            merged["status"] = "degraded"
        if "overall_healthy" in merged:
            merged["overall_healthy"] = merged.get("status") == "healthy"
    else:
        check_status = "pass"
        message = "Invocation owner admits work"
        reason = None
    if reason is not None:
        message = f"{message} ({reason})"
    check = {
        "name": "distributed_invocation_owner",
        "status": check_status,
        "message": message,
        "duration_ms": 0.0,
    }
    if fence_counts is not None:
        check["details"] = fence_counts
    checks.append(check)
    merged["checks"] = checks
    return merged


async def _agent_health_result(agent) -> dict:
    """Compute the detailed health result for a single agent.

    Prefers the agent's ``HealthFeature.get_latest()`` (its cached liveness
    result); falls back to running the check suite directly when the feature is
    absent. The returned dict always carries at least ``status`` and ``checks``.
    Shared by the single-agent and multi-agent (``agent_manager``) branches of
    ``/health/detailed`` so a managed fleet is evaluated with the same logic as
    a lone default agent (#2698).
    """
    features = getattr(agent, 'features', {})
    health_feature = None
    for feat in features.values() if isinstance(features, dict) else features:
        if feat.__class__.__name__ == "HealthFeature":
            health_feature = feat
            break

    if health_feature:
        result = await health_feature.get_latest()
        if isinstance(result, dict):
            return result
        return {"status": "unhealthy", "checks": []}

    # Fallback: run checks directly without the feature. Shares HealthFeature's
    # list rather than repeating it — the two copies had already drifted, and a
    # check missing here reports `healthy` for a state the other calls a
    # warning. HealthFeature is not mandatory, so this path is reachable by
    # design.
    from kestrel_sovereign.features.health.checks import (
        derive_overall_status,
        run_standard_checks,
    )
    from kestrel_sovereign.features.storage_access import (
        resolve_feature_database,
    )

    # HealthFeature uses the feature-internal database resolver during its
    # own initialization.  The fallback must honor that same boundary: a real
    # agent's public ``storage.db`` is a privacy-governed view whose
    # ``backend`` property is intentionally unavailable, while the database
    # health check needs backend lifecycle state to diagnose retained workers.
    db = resolve_feature_database(agent)

    checks = await run_standard_checks(agent, db)
    overall = derive_overall_status(checks)
    return {"status": overall, "checks": checks}


async def _fleet_agent_health_results(agents) -> list:
    """Join actual probes, retaining control instead of diagnostic text.

    Ordinary probe failures remain per-agent diagnostics. Original control
    and cancellation must first join accepted sibling probes and then escape.
    Returning cause-bearing cancellation through asyncio.gather would erase
    that carrier; canonical original Task ownership preserves it instead.
    """
    from kestrel_sovereign._async_ownership import gather_owned

    async def inspect_agent(agent):
        try:
            return await _agent_detailed_health(agent)
        except Exception as error:
            if is_execution_control_error(error):
                raise
            return error

    return await gather_owned(inspect_agent(agent) for agent in agents)


def _roll_up_fleet_status(agent_statuses: list) -> str:
    """Three-state rollup over a managed fleet's per-agent statuses: the worst
    agent's state wins (#2698, #4316).

    - ``unhealthy`` when any managed agent is unhealthy, or none is managed.
    - ``degraded`` when no agent is unhealthy and at least one is degraded.
    - ``healthy`` only when every managed agent is healthy.

    A warning that every agent shares, such as the Stop owner's
    ``idle_heartbeat_down``, stays a warning: an all-``degraded`` fleet reads
    ``degraded``, not ``unhealthy``. One healthy peer cannot mask an agent's
    failure either. A status other than these three counts as ``unhealthy``,
    so an unrecognised state fails closed.
    """
    if not agent_statuses:
        return "unhealthy"
    if any(status not in ("healthy", "degraded") for status in agent_statuses):
        return "unhealthy"
    if "degraded" in agent_statuses:
        return "degraded"
    return "healthy"


@app.get("/health/detailed")
async def health_detailed(request: Request):
    """Authenticated operator diagnostics using the HealthFeature.

    Returns individual check results for database, LLM service,
    memory system, disk space, and context budget. Global auth middleware
    requires an API key, JWT, or OAuth session before this handler runs.
    """
    from kestrel_sovereign.endpoints.agent_helpers import caller_is_sovereign, get_caller
    from kestrel_sovereign.features.health.checks import check_operator_signal_audit_log, derive_overall_status

    scoped_agent = getattr(request.state, "agent", None)
    agent = scoped_agent or getattr(request.app.state, "agent", None)
    manager = getattr(request.app.state, "agent_manager", None)
    caller = get_caller(request)
    if getattr(caller, "delegated_api_key", False) is True:
        # Authentication binds this key to the routed recipient. Its health
        # access covers only the settlement warning for that recipient.
        if scoped_agent is None or _delegated_key_agent(request) is not scoped_agent:
            raise HTTPException(status_code=403, detail="Agent health scope required")
        check = await check_operator_signal_audit_log(scoped_agent, settlements_only=True)
        return {"status": derive_overall_status([check]), "checks": [check]}
    # Tracing status is surfaced on every branch so an off/unreachable trace
    # backend (and its disabled reason) is visible regardless of agent health.
    tracing = await _phoenix_tracing_status(request.app)
    if getattr(request.app.state, "startup_error", None):
        # Host features are started AFTER a startup error is recorded, so a
        # refused host contribution can coexist with this branch — and this is
        # the response an operator reads during exactly that combined failure
        # (#2951).
        return JSONResponse(
            status_code=503,
            content=_with_host_feature_rejections(
                request.app.state,
                {
                    "status": "unhealthy",
                    "error": "Server startup failed",
                    "checks": [],
                    "tracing": tracing,
                },
            ),
        )
    missing_cards = await _missing_required_a2a_cards(request.app, manager)

    def detailed_response(content, status_code=200):
        if missing_cards:
            content = dict(content)
            if status_code == 200:
                content["status"] = "unhealthy"
            if "overall_healthy" in content:
                content["overall_healthy"] = False
            content.setdefault("error", "Required A2A cards unavailable")
            content["missing_a2a_card_registrations"] = missing_cards
            status_code = 503
        content = _with_host_feature_rejections(request.app.state, content)
        if status_code != 200:
            return JSONResponse(status_code=status_code, content=content)
        return content

    _latch_active_scheduler_runner_failures(request.app, agent, manager)
    safe_mode_records = _constitution_safe_mode_records(agent, manager)
    if safe_mode_records:
        # Safe mode does not exclude a refused feature — optional agent features
        # can be rejected in safe mode, and host features start independently of
        # the agent entirely. A diagnostic response that drops the diagnostics is
        # the one place it is least affordable (#2951).
        #
        # Asked of the FLEET, not of the singleton. This branch used to call the
        # single-agent helper, which reads through `getattr` and no-ops on the
        # `None` that every multi-agent host has — and it returns before the
        # fleet walk below, so the diagnostic was dropped in exactly the two
        # conditions that co-occur when a host is already degraded (#3079).
        content = {
            "status": "restricted",
            "constitution_safe_mode": safe_mode_records,
            "checks": [],
            "tracing": tracing,
        }
        rejections = _contribution_rejection_records(agent, manager)
        if rejections:
            content["features_not_loaded"] = rejections
        return detailed_response(content, status_code=503)
    scheduler_workers_available = _active_scheduler_workers_available(
        request.app, agent, manager
    )
    scheduler_failures = _scheduler_readiness_failures(request.app)
    scheduler_unavailable = bool(
        scheduler_failures or not scheduler_workers_available
    )
    if agent:
        try:
            result = await _agent_detailed_health(agent)
        except Exception as error:
            if is_execution_control_error(error):
                raise
            if not scheduler_unavailable:
                raise
            logger.warning(
                "Detailed agent health failed during scheduler outage",
                exc_info=True,
            )
            result = {"status": "unhealthy", "checks": []}
        if isinstance(result, dict):
            # Copied: the result can be HealthFeature's cached history entry,
            # and tracing must not be frozen into it (#4526).
            result = dict(result)
            result.setdefault("tracing", tracing)
            if caller_is_sovereign(request) and (manager is None or scoped_agent is agent):
                checks = result.get("checks", [])
                for index, check in enumerate(checks):
                    if (
                        check.get("name") == "signal_audit_log"
                        and (check.get("details") or {}).get("unverified_legacy_settlement_count")
                    ):
                        audit = await check_operator_signal_audit_log(agent)
                        if (audit.get("details") or {}).get("unverified_legacy_settlements"):
                            result["checks"] = [*checks[:index], audit, *checks[index + 1:]]
                        break
        if scheduler_unavailable:
            content = dict(result) if isinstance(result, dict) else {
                "checks": []
            }
            content.update(
                {
                    "status": "unhealthy",
                    "overall_healthy": False,
                    "error": "Scheduler unavailable",
                    "scheduler_readiness_failures": scheduler_failures,
                }
            )
            content.setdefault("checks", [])
            content.setdefault("tracing", tracing)
            return detailed_response(content, status_code=503)
        return detailed_response(result)

    # No singleton default agent (multi-agent deployments set app.state.agent to
    # None). Resolve health from the live fleet rather than reporting a false
    # total outage while managed agents serve traffic (#2698).
    managed = manager.list_agents() if manager is not None else {}
    if managed:
        names = list(managed.keys())
        results = await _fleet_agent_health_results(managed.values())
        breakdown: dict = {}
        for name, res in zip(names, results):
            if isinstance(res, BaseException):
                breakdown[name] = {
                    "status": "unhealthy",
                    "checks": [],
                    "error": str(res),
                }
            else:
                breakdown[name] = {
                    "status": res.get("status", "unhealthy"),
                    "checks": res.get("checks", []),
                    # Carried through: a fleet entry that says "degraded"
                    # without naming the refused feature reports the symptom
                    # and drops the diagnostic (#2951).
                    **(
                        {"features_not_loaded": res["features_not_loaded"]}
                        if res.get("features_not_loaded")
                        else {}
                    ),
                }
        overall = _roll_up_fleet_status(
            [entry["status"] for entry in breakdown.values()]
        )
        release_check = _agent_release_health_check(manager)
        if release_check is not None and release_check["status"] != "pass":
            overall = _roll_up_fleet_status([overall, "degraded"])
        content = {
            "status": overall,
            "agents": breakdown,
            "checks": [release_check] if release_check is not None else [],
            "tracing": tracing,
            "scheduler_cold_agent_failures": getattr(
                request.app.state, "scheduler_cold_agent_failures", []
            ),
        }
        if scheduler_unavailable:
            content.update(
                {
                    "status": "unhealthy",
                    "overall_healthy": False,
                    "error": "Scheduler unavailable",
                    "scheduler_readiness_failures": scheduler_failures,
                }
            )
            return detailed_response(content, status_code=503)
        return detailed_response(content)

    content = {
        "status": "unhealthy",
        "error": "No agent available",
        "checks": [],
        "tracing": tracing,
    }
    if scheduler_unavailable:
        content.update(
            {
                "overall_healthy": False,
                "error": "Scheduler unavailable",
                "scheduler_readiness_failures": scheduler_failures,
            }
        )
        return detailed_response(content, status_code=503)
    # Host features start independently of agent availability, so "no agent"
    # must still name a refused host feature rather than drop the diagnostic.
    return detailed_response(content)


def _enforce_host_csrf(request: Request):
    """Enforce double-submit CSRF on cookie-authed state-changing host-feature
    requests. Returns a 403 ``JSONResponse`` on failure, else ``None``.

    Only host-feature router paths are checked so per-agent routes and the
    existing management endpoints keep their current behavior (#2293/#2382).
    """
    from kestrel_sovereign.host_features import is_host_feature_path
    from kestrel_sovereign.security.csrf import CSRFError, enforce_csrf

    if request.method not in {"POST", "PUT", "PATCH", "DELETE"}:
        return None
    # Auth runs before the multi-agent routing middleware strips
    # ``/api/agents/{name}``.  Normalize that public alias here so a
    # cookie-authenticated request cannot bypass host-feature CSRF simply by
    # spelling the same route through an agent prefix (#2382 review).
    path = request.scope.get("path", request.url.path)
    # Resolve through the SAME function the routing middleware uses, not a
    # second regex. #2382 normalized only the literal /api/agents/{name}
    # spelling; the lossless /api/agent-routes/{encoded} alias reaches exactly
    # the same host-feature routes, so a private regex here silently stopped
    # covering half of them the moment that alias was added.
    routed = _routed_agent_path(path)
    if routed is not None:
        path = "/" + routed[1]
    if not is_host_feature_path(request.app, path):
        return None
    try:
        enforce_csrf(request, authed_via_cookie=True)
    except CSRFError as exc:
        return api_error_response(
            status_code=403,
            code="csrf_failed",
            message=exc.detail,
        )
    return None


@app.get("/api/host/ui/contributions")
async def host_ui_contributions(request: Request):
    """Host-scoped UI manifest (distinct from per-agent /api/ui/contributions).

    Lists the ES modules each host feature contributes so the console can load
    a host-scoped panel surface. Empty when no host feature ships UI (#2293).
    """
    manifest = getattr(request.app.state, "host_ui_manifest", []) or []
    return {"contributions": manifest}


@app.get("/api/host/csrf")
async def host_csrf_token(request: Request):
    """Issue (or refresh) the double-submit CSRF cookie and return its token.

    The console reads the token from this response (or the cookie) and echoes it
    in the ``X-CSRF-Token`` header on state-changing host-feature requests.
    """
    from kestrel_sovereign.security.csrf import (
        CSRF_COOKIE_NAME,
        generate_csrf_token,
        issue_csrf_cookie,
    )

    token = request.cookies.get(CSRF_COOKIE_NAME) or generate_csrf_token()
    response = JSONResponse(content={"csrf_token": token})
    issue_csrf_cookie(response, token)
    return response


# ---------------------------------------------------------------------------
# Phoenix trace backend: embed-session mint + same-origin reverse proxy (#2570)
# ---------------------------------------------------------------------------

_PHOENIX_PROXY_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]


def _phoenix_supervisor(request: Request):
    """Return the supervised Phoenix, or ``None`` when not enabled/running."""
    return getattr(request.app.state, "phoenix", None)


@app.post("/api/host/phoenix/session")
async def phoenix_embed_session(request: Request):
    """Mint the short-lived embed cookie for the Phoenix iframe (issue #2570).

    Requires standard host auth (``X-API-Key`` or session) — already enforced by
    ``auth_middleware`` before this handler runs. Returns an HttpOnly,
    SameSite=Lax cookie scoped to ``/phoenix`` and never puts a credential in a
    URL. The console calls this with headers, then loads ``/phoenix/``.
    """
    from kestrel_sovereign.phoenix_supervisor import (
        EMBED_COOKIE_PATH,
        EMBED_TTL_SECONDS,
        issue_embed_cookie,
    )

    supervisor = _phoenix_supervisor(request)
    # Mint only while this host's own child holds both of its ports and
    # answers (#4668): is_reachable checks ownership before it probes, so a
    # process that took the port is never vouched for. 503 until then (e.g.
    # during first-boot schema creation).
    if supervisor is None or not await supervisor.is_reachable():
        return _phoenix_not_enabled_json()

    caller = getattr(request.state, "caller", None)
    identity = getattr(caller, "identity", None) or "sovereign"
    secure = os.environ.get("KESTREL_ENV", "development") == "production"

    response = JSONResponse(
        content={
            "ok": True,
            "embed_path": EMBED_COOKIE_PATH + "/",
            "expires_in": EMBED_TTL_SECONDS,
        }
    )
    issue_embed_cookie(response, _SESSION_SECRET, identity=identity, secure=secure)
    return response


def _phoenix_not_enabled_json() -> JSONResponse:
    from kestrel_sovereign.phoenix_supervisor import _phoenix_disabled_response

    return _phoenix_disabled_response()


@app.api_route("/phoenix", methods=_PHOENIX_PROXY_METHODS)
@app.api_route("/phoenix/{path:path}", methods=_PHOENIX_PROXY_METHODS)
async def phoenix_proxy(request: Request, path: str = ""):
    """Same-origin authenticated reverse proxy to the local Phoenix UI (#2570).

    Auth (session cookie, API key, or the minted embed cookie) is enforced by
    ``auth_middleware`` before this runs. Streams the response through so the UI
    functions end-to-end. Returns a clear 503 when Phoenix is not supervised.
    """
    from kestrel_sovereign.phoenix_supervisor import proxy_to_phoenix

    supervisor = _phoenix_supervisor(request)
    return await proxy_to_phoenix(request, supervisor, path)


@app.get("/assets/{path:path}")
@app.head("/assets/{path:path}")
async def phoenix_assets_redirect(request: Request, path: str):
    """Redirect Phoenix's root-absolute dynamic-import chunks into ``/phoenix``.

    Phoenix's Vite bundle honours the root path in its static HTML tags
    (``/phoenix/assets/...``) but *dynamically imported* chunks resolve from the
    build-time base — root-absolute ``/assets/...`` — landing outside the
    ``/phoenix`` cookie scope (observed: ``vendor-shiki``/``rolldown-runtime``
    → 401, broken lazy views). A 307 sends the browser back under ``/phoenix``
    where the embed cookie applies and the authenticated proxy serves the real
    chunk. No data is served here; auth stays enforced at the proxy.
    """
    if _phoenix_supervisor(request) is None:
        raise HTTPException(status_code=404)
    return RedirectResponse(url=f"/phoenix/assets/{path}", status_code=307)


def _server_host(value: str) -> str:
    """Return a non-empty Uvicorn host value for argparse."""
    host = value.strip()
    if not host:
        raise argparse.ArgumentTypeError("host must not be empty")
    return host


def _server_port(value: str) -> int:
    """Return a valid TCP port for argparse."""
    try:
        port = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("port must be an integer") from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def _server_argument_parser(
    environ: Mapping[str, str] | None = None,
) -> argparse.ArgumentParser:
    """Build the direct-server CLI with explicit environment precedence."""
    from kestrel_sovereign.multi_agent.config import (
        DEFAULT_HOST_BIND,
        DEFAULT_HOST_PORT,
        default_host_port,
    )

    env = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(
        prog="python -m kestrel_sovereign.server",
        description="Run the Kestrel Sovereign ASGI server.",
    )
    parser.add_argument(
        "--host",
        type=_server_host,
        default=env.get(_SERVER_HOST_ENV, DEFAULT_HOST_BIND),
        metavar="HOST",
        help=(
            "interface to bind (precedence: --host, KESTREL_SERVER_HOST, "
            f"{DEFAULT_HOST_BIND})"
        ),
    )
    parser.add_argument(
        "--port",
        type=_server_port,
        default=env.get(_SERVER_PORT_ENV, str(default_host_port(environ=env))),
        metavar="PORT",
        help=(
            "TCP port to bind (precedence: --port, PORT, "
            f"{DEFAULT_HOST_PORT})"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the packaged server entry point.

    Resolved values are mirrored into the environment so the application
    lifespan and Uvicorn observe the same effective host/port. ``argparse``
    rejects unsupported or invalid arguments before any socket is opened.
    """
    args = _server_argument_parser().parse_args(argv)
    os.environ[_SERVER_HOST_ENV] = args.host
    os.environ[_SERVER_PORT_ENV] = str(args.port)

    import uvicorn

    from kestrel_sovereign.multi_agent.process_manager import (
        SERVER_GRACEFUL_SHUTDOWN_SECONDS,
    )

    # ``log_config=None``: importing this module already configured logging,
    # and uvicorn's default config would give its own loggers back their
    # untimestamped format.
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        timeout_graceful_shutdown=SERVER_GRACEFUL_SHUTDOWN_SECONDS,
        log_config=None,
    )


if __name__ == "__main__":
    main()
