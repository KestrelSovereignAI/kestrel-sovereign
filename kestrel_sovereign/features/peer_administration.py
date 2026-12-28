"""Sovereign-approved feature changes on a running agent of the same host."""

import asyncio
import json
import logging
import sqlite3
from contextlib import AsyncExitStack

from fastapi import HTTPException
from kestrel_sdk.tools.result import ToolResult

from kestrel_sovereign._async_ownership import await_owned_operation
from kestrel_sovereign.agent.turn_lifecycle import current_turn_is_signal_driven
from kestrel_sovereign.endpoints.features import (
    ConfigUpdateRequest,
    _feature_config_ingress_fence,
    _feature_config_update_lock,
    _settle_feature_transition,
    _update_feature_config_generation,
)
from kestrel_sovereign.execution_custody import (
    execution_observation_error,
    is_execution_control_error,
)
from kestrel_sovereign.feature_registry import (
    feature_disable_refusal,
    get_installed_feature_runtime,
    host_scope_feature_classes,
)
from kestrel_sovereign.features import (
    agent_profile_includes_feature,
    discover_feature_selections,
    ensure_subagent_dispatch,
    get_disabled_features,
)
from kestrel_sovereign.features.security.approval_queue import classify_denial
from kestrel_sovereign.features.security.args_summary import (
    APPROVAL_PREVIEW_LIMIT,
    PEER_PERMISSION_ACTION,
    summarize_args,
)
from kestrel_sovereign.features.security.feature import permission_tool_names
from kestrel_sovereign.features.security.permissions import PermissionChangeRefused
from kestrel_sovereign.hooks.decision_gate import ApprovalAuditEvidence
from kestrel_sovereign.features.security.policy_authority import SOVEREIGN_APPROVAL_SECONDS
from kestrel_sovereign.security.host_authority import (
    HostAuthorityError,
    require_sovereign_caller,
)

# Emma's turn owns its own conversation lock. Bound only admission to the
# peer's locks, so a peer that is waiting on Emma cannot deadlock this turn.
_ADMISSION_SECONDS = 5
# Why a load was staged for the target's next restart, as the admin reports it.
_RESTART_REASONS = {
    "host_scope": (
        "It takes part in a host-wide protocol for every agent on this host, "
        "so it starts only when the agent starts."
    ),
    "web_routes": "It adds web routes, which are mounted only when the agent starts.",
}
logger = logging.getLogger(__name__)


class PeerFeatureChangeRefused(ValueError):
    """A diagnostic safe to share in the requesting chat."""


def _resolve_peer(admin, agent_name: str):
    actor = require_sovereign_caller("Managing another agent's features")
    source = admin.agent
    manager = getattr(source, "_agent_manager", None)
    if (
        manager is None
        or source.features.get(admin.name) is not admin
        or not getattr(admin, "enabled", True)
        or not agent_profile_includes_feature(source, admin.name)
        or manager.get_agent(manager.get_agent_name(source.did) or "") is not source
        or current_turn_is_signal_driven()
    ):
        raise PeerFeatureChangeRefused(
            "Use this feature from the designated admin agent's sovereign chat."
        )
    target = manager.get_agent(agent_name.strip())
    if target is None or not target.did:
        raise PeerFeatureChangeRefused(
            "Choose a running local agent on this Kestrel host."
        )
    if target is source:
        raise PeerFeatureChangeRefused(
            "Use the local feature tools to manage this agent."
        )
    routing_name = manager.get_agent_name(target.did)
    if not routing_name or manager.get_agent(routing_name) is not target:
        raise PeerFeatureChangeRefused("The target agent is no longer available.")
    return actor, routing_name, target


def _check_target_policy(target, name: str, operation: str) -> None:
    if not name.isidentifier():
        raise PeerFeatureChangeRefused(
            "Use the exact feature class name from the catalog."
        )
    if name in get_disabled_features():
        raise PeerFeatureChangeRefused(
            "This host disables this feature for every agent through "
            "KESTREL_DISABLED_FEATURES or [features].disabled in kestrel.toml."
        )
    # ``feature_disable_refusal`` answers why a class may not be *disabled*
    # per agent. That is no reason to refuse adding it (#4601), but such a
    # class protects every agent, so its settings and tool permissions stay
    # outside the admin's reach on a peer.
    if operation != "load" and feature_disable_refusal(name) is not None:
        raise PeerFeatureChangeRefused(
            "Kestrel protects this feature on every agent, so the admin "
            "cannot change its settings or permissions on a peer."
        )
    mandate = target._persisted_spawn_mandate
    if mandate and mandate.features_allowed and name not in mandate.features_allowed:
        raise PeerFeatureChangeRefused(
            "The target agent's mandate does not allow this feature."
        )


def _private_or_ambiguous(schema: dict) -> bool:
    # Objects are replaced as a whole. Refuse any field that could contain
    # credentials we cannot safely preserve through a top-level patch.
    return (
        schema.get("readOnly") is True
        or schema.get("writeOnly") is True
        or schema.get("format") == "password"
        or bool(
            {
                "$ref",
                "allOf",
                "anyOf",
                "oneOf",
                "patternProperties",
                "if",
                "then",
                "else",
                "dependentSchemas",
                "dependencies",
            }
            & schema.keys()
        )
        or (
            (schema.get("type") == "object" or "properties" in schema)
            and schema.get("additionalProperties") is not False
        )
        or any(
            _private_or_ambiguous(child)
            for child in schema.get("properties", {}).values()
            if isinstance(child, dict)
        )
        or (
            isinstance(schema.get("items"), dict)
            and _private_or_ambiguous(schema["items"])
        )
    )


def _declares_value(schema: dict, value: object) -> bool:
    if isinstance(value, dict):
        if schema.get("additionalProperties") is not False:
            return False
        fields = schema.get("properties") or {}
        return all(
            isinstance(fields.get(key), dict) and _declares_value(fields[key], nested)
            for key, nested in value.items()
        )
    if isinstance(value, list):
        item = schema.get("items")
        return isinstance(item, dict) and all(
            _declares_value(item, nested) for nested in value
        )
    return True


def _check_public_patch(feature, patch: dict) -> None:
    schema = feature.config_schema or {}
    fields = schema.get("properties", {})
    for key, value in patch.items():
        declared = fields.get(key)
        if (
            not isinstance(declared, dict)
            or _private_or_ambiguous(declared)
            or not _declares_value(declared, value)
        ):
            raise PeerFeatureChangeRefused(
                "Use only declared non-secret settings. Enter credentials through credential setup."
            )


def _load_source(name: str):
    """The discovered selection or isolated runtime that would provide ``name``."""
    selection = discover_feature_selections().get(name)
    if selection is not None:
        if getattr(selection.feature_class, "requires_explicit_agent_profile", False):
            raise PeerFeatureChangeRefused(
                "This feature requires explicit selection in the host profile."
            )
        return selection, None
    runtime = get_installed_feature_runtime(name)
    if runtime is None or runtime.runtime != "isolated-venv":
        raise PeerFeatureChangeRefused("This feature is not installed on the host.")
    return None, runtime


def _load_candidate(target, name: str):
    selection, runtime = _load_source(name)
    if selection is not None:
        return ensure_subagent_dispatch(selection.feature_class)(target)
    from kestrel_sovereign.features.isolated_runtime import ProxyFeature

    return ProxyFeature(target, runtime)


async def _persist_enabled(target, name: str, actor: str, *, staged: bool) -> bool:
    """Record the delta the target's boot replays; ``False`` if unconfirmed.

    A staged feature exists only as this delta, so an unconfirmed write is a
    refusal rather than a partial result.
    """
    try:
        if target._feature_enablement_store is None:
            raise PeerFeatureChangeRefused(
                "The target's feature enablement store is unavailable."
            )
        await target.persist_feature_enablement("feature", name, "enabled", actor=actor)
    except Exception as error:
        if is_execution_control_error(error):
            raise
        logger.warning(
            "Could not confirm peer feature enablement persistence (%s)",
            type(error).__name__,
        )
        if staged:
            raise PeerFeatureChangeRefused(
                "The feature needs a restart, but Kestrel could not confirm its startup enablement."
            ) from None
        return False
    return True


async def _load(target, name: str, current, actor: str) -> dict:
    from kestrel_sovereign.kestrel_agent import FeatureRoutesRequireStartup

    if current is not None and getattr(current, "enabled", True):
        return {"status": "already_enabled"}
    if name in host_scope_feature_classes():
        # A host-scope class takes part in a host-wide protocol (#3234). It
        # can never be disabled, so its lifecycle only ever runs at boot:
        # RestartCoordinatorFeature.initialize, for one, recovers rows on the
        # premise that any in flight were left by a previous process. Do not
        # start one live in a running peer; record it for the peer's boot.
        _load_source(name)
        await _persist_enabled(target, name, actor, staged=True)
        return {"status": "pending_restart", "restart_reason": "host_scope"}
    feature = current if current is not None else _load_candidate(target, name)
    staged = False
    try:
        await target._activate_feature_runtime(
            feature,
            notify_ready=False,
            allow_new_web_routes=current is not None,
        )
    except FeatureRoutesRequireStartup:
        staged = True
    try:
        confirmed = await _persist_enabled(target, name, actor, staged=staged)
    finally:
        if not staged:
            await target._notify_feature_runtime_ready(feature)
    if staged:
        return {"status": "pending_restart", "restart_reason": "web_routes"}
    return {"status": "enabled" if confirmed else "persistence_unconfirmed"}


def _permission_store(target, feature, feature_name, changes):
    if (
        feature is None
        or not getattr(feature, "enabled", True)
        or feature.name != feature_name
    ):
        raise PeerFeatureChangeRefused("Choose an enabled feature on the peer.")
    if (
        not isinstance(changes, dict)
        or not changes
        or not changes.keys() <= permission_tool_names(feature)
    ):
        raise PeerFeatureChangeRefused(
            "Provide an explicit set of active tools on this feature."
        )
    security = target.features.get("SecurityFeature")
    if (
        security is None
        or not getattr(security, "enabled", True)
        or security.permission_store is None
    ):
        raise PeerFeatureChangeRefused("The target permission store is unavailable.")
    return security.permission_store


def inspect_peer_features(admin, agent_name: str, feature_name: str = "") -> ToolResult:
    try:
        _, routing_name, target = _resolve_peer(admin, agent_name)
        if feature_name:
            feature = target.features.get(feature_name)
            if feature is None:
                return ToolResult.failed(
                    f"{feature_name} is not loaded on {routing_name}."
                )
            schema = feature.config_schema or {}
            fields = {
                name: {
                    "type": prop.get("type"),
                    "description": prop.get("description", ""),
                }
                for name, prop in schema.get("properties", {}).items()
                if isinstance(prop, dict) and not _private_or_ambiguous(prop)
            }
            tools = sorted(permission_tool_names(feature))
            return ToolResult.ok(
                f"Found {feature_name} on {routing_name}. Tools include {', '.join(tools)}."
                if tools
                else f"Found {feature_name} on {routing_name} with no active tools.",
                data={
                    "agent": routing_name,
                    "feature": feature_name,
                    "enabled": getattr(feature, "enabled", True),
                    "settings": fields,
                    "tools": tools,
                },
            )
        return ToolResult.ok(
            f"Found {routing_name}.",
            data={
                "agent": routing_name,
                "features": [
                    {"feature": name, "enabled": getattr(feature, "enabled", True)}
                    for name, feature in sorted(target.features.items())
                ],
            },
        )
    except (HostAuthorityError, PeerFeatureChangeRefused) as error:
        return ToolResult.failed(str(error))


async def request_peer_feature_change(
    admin,
    tool_name: str,
    agent_name: str,
    feature_name: str,
    patch: dict | None = None,
    *,
    permissions: dict[str, str] | None = None,
) -> ToolResult:
    """Hold no target locks during approval, then mutate the exact live generation."""
    operation = "configure" if patch is not None else "load"
    permission_tool = "kestrel_admin_set_permissions"
    if permissions is not None or tool_name == permission_tool:
        if (
            admin.name != "KestrelAdminFeature"
            or tool_name != permission_tool
            or patch is not None
            or not isinstance(permissions, dict)
        ):
            return ToolResult.failed(
                "Use the designated admin's permission tool with explicit levels."
            )
        operation = "permissions"
    approved_permissions = None
    applying_permissions = False

    async def record_failure(decision: str, reason: str) -> None:
        # The target may have retired. Record the actual outcome alongside
        # the original operator decision, without copying exception details.
        try:
            await security.permission_store.log_decision(
                admin.name,
                tool_name,
                PEER_PERMISSION_ACTION,
                decision,
                "once",
                summarize_args(
                    {**approved_permissions, "reason": reason},
                    audit_action=PEER_PERMISSION_ACTION,
                ),
            )
        except sqlite3.Error:
            logger.exception(
                "Unable to record peer permission outcome for approval %s",
                approved_permissions["approval_audit_id"],
            )

    try:
        actor, routing_name, target = _resolve_peer(admin, agent_name)
        _check_target_policy(target, feature_name, operation)
        current = target.features.get(feature_name)
        target_did = target.did
        if current is not None and getattr(
            type(current), "requires_explicit_agent_profile", False
        ):
            raise PeerFeatureChangeRefused(
                "This feature is controlled by the host profile."
            )
        if patch is not None:
            patch = _copy_patch(patch)
            if current is None:
                raise PeerFeatureChangeRefused(
                    "Load this feature before configuring it."
                )
            _check_public_patch(current, patch)

        security = admin.agent.features.get("SecurityFeature")
        if (
            security is None
            or not getattr(security, "enabled", True)
            or security.approval_queue is None
        ):
            raise PeerFeatureChangeRefused(
                "This admin agent's approval queue is unavailable."
            )
        queue = security.approval_queue
        details = {
            "operation": operation,
            "agent": routing_name,
            "agent_did": target_did,
            "feature": feature_name,
        }
        plan = None
        if permissions is not None:
            # Never retain a mutable tool argument across the approval wait.
            changes = dict(permissions)
            store = _permission_store(target, current, feature_name, changes)
            admin_did = admin.agent.did
            try:
                plan = await store.preview_permission_changes(feature_name, changes)
            except sqlite3.Error as error:
                if is_execution_control_error(error):
                    raise
                return ToolResult.failed(
                    "Kestrel could not read the peer's permissions. No approval was requested."
                )
            details.update(
                actor=actor,
                admin_did=admin_did,
                global_auto=plan.global_auto,
                changes=plan.preview(),
            )
        if patch is not None:
            details["settings"] = patch
        if len(json.dumps(details, indent=2)) > APPROVAL_PREVIEW_LIMIT:
            raise PeerFeatureChangeRefused(
                "Split the request into smaller changes so the full approval can be reviewed."
            )
        evidence = ApprovalAuditEvidence() if plan else None
        approved, scope = await queue.request_approval(
            admin.name,
            tool_name,
            details,
            timeout=SOVEREIGN_APPROVAL_SECONDS,
            sovereign_once=True,
            audit_action=PEER_PERMISSION_ACTION if plan else "peer_feature_change",
            audit_evidence=evidence,
        )
        if not approved:
            decision = classify_denial(scope)
            return ToolResult.failed(
                f"Feature change {'declined' if decision.is_user_denial else 'not approved'}: {decision.description}."
            )

        if plan:
            if scope != "once" or evidence.row_id is None:
                raise PeerFeatureChangeRefused(
                    "A recorded one-time approval is required."
                )
            approved_permissions = {**details, "approval_audit_id": evidence.row_id}

        async with AsyncExitStack() as stack:
            async with asyncio.timeout(_ADMISSION_SECONDS):
                await stack.enter_async_context(_feature_config_update_lock(target))
                lease = (
                    await stack.enter_async_context(
                        _feature_config_ingress_fence(current)
                    )
                    if patch is not None
                    else None
                )

            def validate():
                current_actor, resolved_name, resolved = _resolve_peer(
                    admin, routing_name
                )
                if (
                    actor != current_actor
                    or resolved_name != routing_name
                    or resolved is not target
                    or target.did != target_did
                    or target.features.get(feature_name) is not current
                ):
                    raise PeerFeatureChangeRefused(
                        "The agent or feature changed while approval was pending. Ask again."
                    )
                _check_target_policy(target, feature_name, operation)
                if plan and (
                    admin.agent.did != admin_did
                    or admin.agent.features.get("SecurityFeature") is not security
                    or security.approval_queue is not queue
                    or not getattr(security, "enabled", True)
                    or _permission_store(target, current, feature_name, changes)
                    is not store
                ):
                    raise PeerFeatureChangeRefused(
                        "The permission authority changed. Ask again."
                    )

            async def apply():
                nonlocal applying_permissions
                validate()
                if plan:
                    applying_permissions = True
                    await store.apply_permission_changes(
                        plan, approved_permissions, validate=validate
                    )
                    return {
                        "status": "applied",
                        "changes": plan.preview(),
                        "global_auto": plan.global_auto,
                        "agent_did": target_did,
                    }
                if patch is None:
                    return await _load(target, feature_name, current, actor)
                _check_public_patch(current, patch)
                await _update_feature_config_generation(
                    target,
                    current,
                    feature_name,
                    ConfigUpdateRequest(config=patch),
                    lease,
                    merge_nonsecret=True,
                )
                return {"status": "configured"}

            result = await _settle_feature_transition(
                target,
                apply,
                feature_name=feature_name,
                operation=operation,
                admission_timeout=_ADMISSION_SECONDS,
            )
    except (asyncio.CancelledError, Exception) as error:
        interrupted = isinstance(
            error, asyncio.CancelledError
        ) or is_execution_control_error(error)
        refused = isinstance(
            error,
            (HostAuthorityError, PeerFeatureChangeRefused, PermissionChangeRefused),
        )
        timed_out = isinstance(error, TimeoutError)
        busy_peer = (
            timed_out and approved_permissions is not None and not applying_permissions
        )
        if approved_permissions is not None:
            # Admission timeout precedes any write. A withdrawal or failure
            # during application can race an already-admitted commit.
            if interrupted:
                status, reason = "unconfirmed", "interrupted"
            elif refused:
                status, reason = "not_applied", "revalidation_failed"
            elif busy_peer:
                status, reason = "not_applied", "admission_timeout"
            else:
                status, reason = "unconfirmed", "application_error"

            # A Stop can arrive even while recording an ordinary refusal.
            # Keep ownership of every outcome write through completion.
            outcome = await await_owned_operation(
                record_failure(status, reason), retain_originals=True
            )
            if outcome.error is not None or outcome.cancellation is not None:
                raise execution_observation_error(
                    error if interrupted else None,
                    outcome.error,
                    outcome.cancellation,
                    prefer_cancellation=True,
                )
        if interrupted:
            raise
        if refused:
            return ToolResult.failed(str(error))
        if timed_out:
            if busy_peer:
                return ToolResult.failed(
                    "The peer was busy. No permissions changed. Ask again when it is idle."
                )
            return ToolResult.failed(
                "The feature change timed out. Check its state before retrying."
            )
        # Feature code and validation errors can quote stored configuration.
        logger.warning(
            "Peer feature %s did not complete (%s)", operation, type(error).__name__
        )
        detail = (
            "The feature rejected these settings."
            if isinstance(error, HTTPException) and error.status_code == 422
            else "Kestrel could not confirm the feature change. Check its state before retrying."
        )
        return ToolResult.failed(detail)

    result.update(agent=routing_name, feature=feature_name)
    if result["status"] == "applied":
        summary = ", ".join(
            f"{edit.tool} → {edit.proposed.value}" for edit in plan.edits
        )
        return ToolResult.ok(
            f"Applied {len(plan.edits)} tool permission changes for {feature_name} on {routing_name}. "
            f"{summary}. Global Auto remains {plan.global_auto}.",
            data=result,
        )
    if result["status"] == "pending_restart":
        return ToolResult.ok(
            f"{feature_name} will load on {routing_name} at its next restart. "
            + _RESTART_REASONS[result["restart_reason"]],
            data=result,
        )
    if result["status"] == "persistence_unconfirmed":
        return ToolResult.partial(
            confirmation=f"Loaded {feature_name} on {routing_name}.",
            error="Kestrel could not confirm that it will stay enabled after restart.",
            data=result,
        )
    verb = {
        "configured": "Configured",
        "enabled": "Loaded",
        "already_enabled": "Already enabled",
    }[result["status"]]
    return ToolResult.ok(f"{verb} {feature_name} on {routing_name}.", data=result)


def _copy_patch(patch: dict) -> dict:
    if not isinstance(patch, dict):
        raise PeerFeatureChangeRefused("Supply the settings as a JSON object.")
    try:
        encoded = json.dumps(patch, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as error:
        raise PeerFeatureChangeRefused("Settings must be valid JSON.") from error
    # Leave room for the target and action in the approval preview.
    if not patch or len(encoded) > 3000:
        raise PeerFeatureChangeRefused("Provide a small, nonempty set of settings.")
    return json.loads(encoded)
