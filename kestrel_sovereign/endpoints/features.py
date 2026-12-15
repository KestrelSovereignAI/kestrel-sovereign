"""Feature Store API — catalog, install, enable, disable, configure features."""

import asyncio
import inspect
import logging
import subprocess
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from kestrel_sovereign._async_ownership import await_owned_task
from kestrel_sovereign.execution_custody import execution_terminal_error, is_execution_control_error
from kestrel_sovereign.endpoints.agent_helpers import (
    get_agent,
    get_caller,
    caller_is_sovereign,
    require_sovereign_host_lifecycle,
)
from kestrel_sovereign.features.config_validation import (
    FeatureConfigInvalid,
    validate_feature_config,
)
from kestrel_sovereign.features.isolated_runtime import (
    IsolatedRuntimeConfigGenerationChanged,
)
from kestrel_sovereign.feature_registry import (
    feature_disable_refusal,
    FeaturePackageInfo,
    FeatureStatus,
    get_all_skills,
    get_package_for_feature,
    get_registry,
    get_skills_for_package,
)
from kestrel_sovereign.multi_agent.config import MANDATORY_FEATURES
from kestrel_sovereign.ui_capabilities import (
    active_feature_class_names,
    compute_feature_capabilities,
)
from kestrel_sovereign.ui_contributions import compute_ui_manifest

logger = logging.getLogger(__name__)

router = APIRouter(tags=["features"])

# Every installer subprocess started from an HTTP request is bounded. Nothing on
# the other end of the socket can interrupt one, so an unbounded call is not a
# slow request, it is a wedged one. This bounds the feature install AND the core
# repair that may follow it (issue #2949) — the repair runs a second installer,
# and the resolver or network problem that hung the first hangs it identically.
#
# The repair gets its OWN budget rather than the remainder of the install's: a
# timed-out install is precisely when core is most likely to have been left
# swapped mid-write, so starving the restore there would trade a hung request
# for a host running a core nobody declared. The bound is per installer
# subprocess, so the worst case is a small multiple of it — two here, and one
# more on a host with no uv, where a scoped reinstall takes two passes
# (`cli_features._install_commands`). Every path still terminates, which is the
# property a caller with nobody watching needs; the multiple is the price.
INSTALL_TIMEOUT_SECONDS = 300


def _core_requirement_unsatisfied(package_spec: str) -> Optional[str]:
    """Describe *package_spec*'s unmet requirement on core, or None.

    Asked after a repair: the restored core may be exactly the version the
    just-installed package could not accept. Reads the installed metadata rather
    than the install command, because the requirement that matters is the one
    the artifact on disk actually declares.

    A NARROWING of the general question — which of this package's own
    requirements does the venv not satisfy — kept narrow because this decides
    only whether to upgrade an otherwise-successful response to an error, and
    the only requirement a just-repaired core can have broken is the one ON
    core. The marker rule and the reading itself are shared, so "is this
    requirement active for this interpreter and these extras" has one answer
    everywhere it is asked (#3080).

    Any lookup failure yields None — a diagnostic that cannot read the metadata
    must not manufacture a failure for a package that may be fine. This does
    not weaken the fail-closed rule that governs the install guard: core's
    conformance to its declared source is verified independently and has
    already passed by the time this is asked. This only decides whether to
    upgrade an otherwise-successful response to an error, so "cannot tell" must
    not become "cannot load".
    """
    from kestrel_sovereign import cli_features
    from kestrel_sovereign.feature_reconcile import (
        CORE_DISTRIBUTION,
        canonical_package,
        requested_extras,
    )

    try:
        name = canonical_package(package_spec.split("[")[0].split("=")[0].strip())
        unmet = cli_features._unsatisfied_requirements(
            name, requested_extras(package_spec),
        )
    except Exception:  # noqa: BLE001
        return None

    for requirement in unmet:
        # Canonical identity, not the rendered text: a metadata name keeps
        # whatever spelling it was written with, so matching on the sentence
        # misses `Kestrel_Sovereign` and hits `kestrel-sovereign-sdk`.
        #
        # `certain` is the documented rule of this surface — "cannot tell" must
        # not become "cannot load" — and is deliberately not exercised
        # end-to-end here: an uncertain CORE record needs core's own installed
        # version to be unparseable, and the guard's shape check fails on that
        # long before this is asked. The record's contract is pinned at the
        # helper instead. The manifest gate makes the opposite call on the same
        # field, and both are right for their consequences.
        if requirement.name != CORE_DISTRIBUTION or not requirement.certain:
            continue
        return requirement.detail
    return None


#: Serializes the whole snapshot -> install -> resolve sequence.
#
# Two overlapping install requests otherwise run it concurrently in worker
# threads against ONE environment, and both halves break:
#
#   * the installs themselves — on a host without uv the fallback is a
#     multi-pass pip sequence, and concurrent pip writes to one environment are
#     unsupported and can leave package metadata corrupt;
#   * the guard — each request snapshots core before its install and compares
#     after, so B's install lands inside A's window and A reports it as drift,
#     "repairs" a core nobody moved, and B then sees THAT as drift. Two correct
#     installs manufacture two spurious CORE_UNSAFE verdicts between them.
#
# In-process only, and deliberately named as such: agents share one host
# process, so this covers agent-vs-agent, which is the reachable case on a
# multi-agent host where features can self-install. It does NOT serialize
# against a concurrent `kestrel feature install` in a separate process — that
# needs a filesystem lock, and is tracked rather than pretended to be handled.
_INSTALL_LOCK = asyncio.Lock()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class ConfigUpdateRequest(BaseModel):
    """Partial config update for a feature."""

    config: Dict[str, Any]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _package_disable_refusal(info: FeaturePackageInfo) -> Optional[str]:
    """Why this package cannot be disabled per agent, or ``None``.

    The server's own answer (``feature_disable_refusal``), published so the
    console draws no Disable that would only 409 — for mandatory and
    host-scope classes alike, rather than a client-side proxy that knows one
    of the two (kestrel-sovereign#3234).
    """
    for class_name in info.features:
        reason = feature_disable_refusal(class_name)
        if reason is not None:
            return reason
    return None


def _feature_package_to_dict(info: FeaturePackageInfo) -> Dict[str, Any]:
    """Serialize a FeaturePackageInfo to a JSON-safe dict."""
    d = asdict(info)
    d["status"] = info.status.value
    d["boundary"] = info.boundary.value
    d["installable"] = info.installable
    d["skills"] = [asdict(s) for s in info.skills]
    d["disable_refusal"] = _package_disable_refusal(info)
    return d


def _get_enabled_class_names(agent) -> set:
    """Return the set of Feature class names currently enabled on *agent*."""
    return active_feature_class_names(agent)


def _caller_can_manage_features(request: Request) -> bool:
    """Whether the request's caller passes the mutation routes' authority gate.

    The same predicate ``require_sovereign_host_lifecycle`` enforces, asked
    without raising, so a catalog read can tell the console which controls
    to draw (kestrel-sovereign#3234). Absent or non-sovereign caller → False.
    """
    return caller_is_sovereign(request)


def _registry_info(agent, name: str) -> Optional[FeaturePackageInfo]:
    """Resolve a catalog stable ID or Feature class name to package metadata."""
    registry = get_registry(enabled_class_names=_get_enabled_class_names(agent))
    for stable_id, info in registry.items():
        if name in {stable_id, info.name} or name in info.features:
            return info
    return None


def _get_loaded_features_or_404(agent, name: str) -> List[tuple[str, Any]]:
    """Resolve a class name or package stable ID to loaded feature instances."""
    features = getattr(agent, "features", {}) or {}
    if name in features:
        return [(name, features[name])]

    info = _registry_info(agent, name)
    if info is None:
        raise HTTPException(
            status_code=404,
            detail=f"Feature '{name}' not found in registry",
        )
    loaded = [
        (class_name, features[class_name])
        for class_name in info.features if class_name in features
    ]
    if not loaded:
        raise HTTPException(
            status_code=404,
            detail=f"Feature '{name}' not loaded on this agent",
        )
    return loaded


def _get_feature_or_404(agent, name: str):
    """Look up a loaded Feature by class name, raising 404 if not found."""
    features = getattr(agent, "features", {})
    feature = features.get(name)
    if feature is None:
        raise HTTPException(status_code=404, detail=f"Feature '{name}' not loaded on this agent")
    return feature


def _tool_to_dict(tool) -> Dict[str, Any]:
    """Serialize an AgentTool to a JSON-safe dict."""
    schema = tool.schema
    return {
        "name": schema.name,
        "description": schema.description,
        "category": schema.category.value if hasattr(schema.category, "value") else str(schema.category),
        "parameters": schema.parameters,
        "command_prefix": getattr(schema, "command_prefix", None),
    }


# ---------------------------------------------------------------------------
# Feature catalog endpoints
# ---------------------------------------------------------------------------


@router.get("/api/features")
async def list_features(
    request: Request,
    status: Optional[str] = Query(None, description="Filter by status: available, installed, enabled, disabled"),
    tag: Optional[str] = Query(None, description="Filter by tag"),
) -> Dict[str, Any]:
    """
    Full feature catalog with status per feature.

    Returns all known features from the registry with their runtime status
    (available / installed / enabled / disabled).
    """
    agent = get_agent(request)
    enabled = _get_enabled_class_names(agent)
    registry = get_registry(enabled_class_names=enabled)

    results = []
    for info in registry.values():
        if status and info.status.value != status:
            continue
        if tag and tag not in info.tags:
            continue
        results.append(_feature_package_to_dict(info))

    return {
        "features": results,
        "count": len(results),
        # Whether THIS caller may install/remove/enable/disable/configure
        # (sovereign only, #3214/#3234). Lets the console hide controls that
        # would only 403, the way `GET /api/agents` publishes
        # `can_create_agents` for the danger zone. Reads stay open.
        "can_manage_features": _caller_can_manage_features(request),
    }


@router.get("/api/features/installed")
async def list_installed_features(request: Request) -> Dict[str, Any]:
    """
    Only installed/enabled features with their tools.

    Returns features that are currently loaded on the agent, along with the
    tools each feature exposes.
    """
    agent = get_agent(request)
    features = getattr(agent, "features", {})

    results = []
    for name, feature in features.items():
        tools = feature.get_tools()
        pkg = get_package_for_feature(name)
        entry: Dict[str, Any] = {
            "name": name,
            "tool_name": feature.tool_name,
            "description": feature.tool_description,
            "tools": [_tool_to_dict(t) for t in tools],
        }
        if pkg:
            entry["package"] = pkg.package
            entry["tags"] = pkg.tags
            entry["icon"] = pkg.icon
            entry["core"] = pkg.core
            entry["boundary"] = pkg.boundary.value
        results.append(entry)

    return {
        "features": results,
        "count": len(results),
        "can_manage_features": _caller_can_manage_features(request),
    }


# ---------------------------------------------------------------------------
# UI capability derivation (#2041)
# ---------------------------------------------------------------------------


@router.get("/api/ui/capabilities")
async def get_ui_capabilities(request: Request) -> Dict[str, Any]:
    """Feature-backed UI capability set for the current agent.

    Each key is a feature's registry name; the value is whether that feature is
    enabled on this agent. The frontend merges this over its core/static
    defaults — see ``mergeCapabilities`` in ``api_client.mjs``. Re-fetched after
    a runtime enable/disable so the UI re-gates without a page reload.
    """
    agent = get_agent(request)
    return {"capabilities": compute_feature_capabilities(agent)}


@router.get("/api/ui/contributions")
async def get_ui_contributions(request: Request) -> Dict[str, Any]:
    """Merged UI-asset manifest for the current agent's ENABLED features.

    Each entry is ``{feature, capability, modules: [...], css: [...]}`` where
    ``modules``/``css`` are same-origin asset URLs (out-of-tree features are
    served under ``/features/{name}/static/``). The frontend boot loader
    dynamically ``import()``s each module in declared order so a pip-installed
    feature can mount slot contributions with no edits to core ``static/`` or
    ``app.js``. Disabled / uninstalled features contribute nothing, and remote /
    cross-origin module URLs are rejected when the manifest is built.
    """
    agent = get_agent(request)
    return {"contributions": compute_ui_manifest(agent)}


# ---------------------------------------------------------------------------
# Single-feature detail & lifecycle
# ---------------------------------------------------------------------------


@router.get("/api/features/{name}")
async def get_feature_detail(request: Request, name: str) -> Dict[str, Any]:
    """
    Detail view for a feature.

    Returns description, tools provided, hooks registered, config schema,
    package info, and install instructions.
    """
    agent = get_agent(request)
    features = getattr(agent, "features", {})

    # Try loaded feature first
    feature = features.get(name)
    if feature is not None:
        tools = feature.get_tools()
        hooks = feature.get_hooks()
        pkg = get_package_for_feature(name)

        detail: Dict[str, Any] = {
            "name": name,
            "tool_name": feature.tool_name,
            "description": feature.tool_description,
            "status": (
                "enabled" if getattr(feature, "enabled", True) else "disabled"
            ),
            "tools": [_tool_to_dict(t) for t in tools],
            "hooks": [{"name": h.name, "events": [e.value for e in h.events]} for h in hooks] if hooks else [],
            "config_schema": feature.config_schema,
        }
        # The server's own disable answer for this loaded class, published
        # for every loaded feature (registry-known or not) so the console
        # never draws a Disable that would only 409 (#3234).
        detail["disable_refusal"] = feature_disable_refusal(name)
        if pkg:
            detail["package"] = pkg.package
            detail["git"] = pkg.git
            detail["tags"] = pkg.tags
            detail["icon"] = pkg.icon
            detail["core"] = pkg.core
            detail["host_scope"] = pkg.host_scope
            detail["boundary"] = pkg.boundary.value
            detail["installable"] = pkg.installable
            detail["skills"] = [asdict(s) for s in pkg.skills]
            detail["install_instructions"] = f"pip install {pkg.package}" if not pkg.core else None
        return detail

    # Not loaded — look up in registry
    info = _registry_info(agent, name)
    if info is not None:
        d = _feature_package_to_dict(info)
        d["install_instructions"] = f"pip install {info.package}" if not info.core else None
        return d

    raise HTTPException(status_code=404, detail=f"Feature '{name}' not found in registry or loaded features")


@router.post(
    "/api/features/{name}/install",
    dependencies=[Depends(require_sovereign_host_lifecycle)],
)
async def install_feature(request: Request, name: str) -> Dict[str, Any]:
    """
    Install a feature package via pip.

    Requires the sovereign principal. A governed agent has no sovereign
    credential of its own, so it cannot reach this — but the check is on
    the caller's authority, not on which agent the request was routed
    to. The requirement used to be documentation only: the handler
    resolved the routed agent and installed, so any authenticated caller
    routed to any agent could run pip against the shared interpreter
    every agent on the host is loaded from (#3214).

    The guard is a route dependency, not a call in the body, so it runs
    before the registry lookup below and the refusal is the same whether
    or not the package exists. That keeps the refusal from being a probe;
    it does not hide the catalogue, which `GET /api/features` serves to
    anyone.
    """
    agent = get_agent(request)

    # Look up package info from registry
    pkg_info = _registry_info(agent, name)

    if pkg_info is None:
        raise HTTPException(status_code=404, detail=f"Feature '{name}' not found in registry")

    if pkg_info.core:
        raise HTTPException(status_code=400, detail=f"Feature '{name}' is a core feature and is already installed")

    if pkg_info.status != FeatureStatus.AVAILABLE:
        raise HTTPException(status_code=400, detail=f"Feature '{name}' is already installed")

    # Install via pip in a subprocess, through the SAME core guard the CLI uses:
    # this package depends on kestrel-sovereign, so an unguarded install can
    # resolve core from the index and replace the running (often editable) core
    # with a wheel copy. Installing from the console is not a safer path than
    # installing from the CLI (issue #2949).
    from kestrel_sovereign.cli_features import (
        CoreInstallGuard,
        FeatureRecordError,
        record_feature_install,
    )

    package_spec = pkg_info.package

    # The snapshot, the install and the resolve are ONE transaction over a
    # shared environment (see _INSTALL_LOCK). Holding the lock across all three
    # is the point: snapshotting outside it would let another install land
    # between the snapshot and the compare, which is the drift this guard would
    # then report against an environment nobody actually broke.
    #
    # Run as a shielded task rather than inline, because cancelling an
    # `asyncio.to_thread` await does NOT stop the worker thread or the installer
    # subprocess it is running. Inline, a cancelled request unwinds `async with`
    # and releases the lock immediately while that abandoned installer keeps
    # writing — so the next request snapshots a venv still being mutated, which
    # is exactly the concurrent-write and false-drift pair the lock exists to
    # prevent. Shielding keeps the task alive to its own terminal state, and the
    # lock is released by the task itself, so the guarantee survives a client
    # that hangs up mid-install.
    # The snapshot, the install and the resolve are ONE transaction over a
    # shared environment (see _INSTALL_LOCK): snapshotting outside it would let
    # another install land between the snapshot and the compare, and the guard
    # would report that as drift against an environment nobody broke.
    #
    # The lock is acquired OUTSIDE the shield, deliberately. Shielding the wait
    # as well meant a request cancelled while QUEUED behind another install
    # survived its own cancellation, kept waiting, and then installed a package
    # nobody was asking for any more. Cancellation while waiting MUST prevent
    # the mutation.
    #
    # Once the installer is running, cancellation cannot stop it — cancelling an
    # `asyncio.to_thread` await does not stop the worker thread or its
    # subprocess — so that half is shielded and the task releases the lock
    # itself. Releasing from the awaiting request would free the venv to the
    # next install while an abandoned installer was still writing.
    await _INSTALL_LOCK.acquire()

    async def _guarded_install():
        try:
            guard = await asyncio.to_thread(CoreInstallGuard.snapshot)

            install_error: Optional[Tuple[int, str]] = None
            try:
                result = await asyncio.to_thread(
                    guard.run, [package_spec], timeout=INSTALL_TIMEOUT_SECONDS,
                )
                if result.returncode != 0:
                    logger.error(
                        f"pip install failed for {package_spec}: {result.stderr}"
                    )
                    detail = f"Installation failed: {result.stderr[:500]}"
                    lock_note = guard.lock_bound_note()
                    if lock_note:
                        detail = f"{detail}\nnote: {lock_note}"
                    install_error = (500, detail)
            except subprocess.TimeoutExpired:
                install_error = (504, "Installation timed out")

            # Detection half, on EVERY path — a failed or timed-out install is
            # not a reason to skip it. pip installs dependencies before the
            # requested package can fail, and a timeout kills the process
            # mid-write, so both can leave core swapped for an index wheel.
            # Returning the install error without looking would leave that swap
            # in place, unnamed.
            #
            # Bounded, because this repairs by running another installer: an
            # unbounded one would hang the request the install timeout exists to
            # prevent. A repair that hits the bound comes back as an unrepaired
            # outcome carrying the manual restore command.
            outcome = await asyncio.to_thread(
                guard.resolve, timeout=INSTALL_TIMEOUT_SECONDS,
            )

            # The package is in the venv, so the host manifest has to say so:
            # unrecorded, the next `kestrel update` uninstalls it (#4127).
            # After the drift check, which must run on every path, and inside
            # the lock, which also serialises this edit of the manifest.
            record_error: Optional[str] = None
            if install_error is None:
                try:
                    await asyncio.to_thread(record_feature_install, package_spec)
                except FeatureRecordError as exc:
                    logger.error("recording %s failed: %s", package_spec, exc)
                    record_error = exc.describe()

            # Inside the lock, deliberately. This reads LIVE environment state
            # (core's installed version), and a queued install is waiting to
            # mutate exactly that. Read outside, it could observe a transient
            # core that the next request puts up and takes back down, and answer
            # about an environment that never outlived the read. Every reading
            # of the environment this response describes belongs to the critical
            # section that owns it — the earlier fix moved snapshot/install/
            # resolve in and left this one, added later, outside.
            unsatisfied: Optional[str] = None
            if (
                install_error is None
                and outcome.drift is not None
                and outcome.conforming
            ):
                unsatisfied = await asyncio.to_thread(
                    _core_requirement_unsatisfied, package_spec,
                )
            return install_error, outcome, unsatisfied, record_error
        finally:
            _INSTALL_LOCK.release()

    install_error, outcome, unsatisfied, record_error = await asyncio.shield(
        asyncio.create_task(_guarded_install())
    )

    if outcome.drift is not None:
        logger.error("core install changed during %s install:\n%s", package_spec, outcome.describe())

    if install_error is not None:
        status_code, detail = install_error
        raise HTTPException(
            status_code=status_code,
            detail=detail if outcome.drift is None else f"{detail}\n{outcome.describe()}",
        )

    if not outcome.conforming:
        # The package installed, but the host is now running a core nobody
        # declared and the restore failed. That is not a 2xx: the operator has
        # to run the named command before this host is trustworthy again.
        raise HTTPException(
            status_code=500,
            detail=f"Package '{package_spec}' installed, but {outcome.describe()}",
        )

    if record_error is not None:
        raise HTTPException(
            status_code=500,
            detail=(
                record_error if outcome.drift is None
                else f"{record_error}\n{outcome.describe()}"
            ),
        )

    if outcome.drift is None:
        return {
            "status": "installed",
            "package": package_spec,
            "message": f"Package '{package_spec}' installed. Restart the agent to load the feature.",
        }

    # Core drifted and was restored — but the package that MOVED core is very
    # often the reason it moved: a feature requiring core >=0.53 pulls 0.53 in,
    # the repair puts 0.52 back, and now the freshly installed feature has an
    # unsatisfied dependency. Telling the UI "installed, restart the agent"
    # there is a completed-install report over an environment that cannot load
    # it, which is the shape of failure this whole guard exists to stop.
    if unsatisfied:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Package '{package_spec}' installed and then moved core; core "
                f"was restored, which leaves {unsatisfied}. The package is "
                "present but cannot load. Move core to a version it accepts, or "
                "uninstall the package."
            ),
        )

    return {
        "status": "installed_with_core_drift",
        "package": package_spec,
        "core_drift": outcome.drift,
        "core_restored": True,
        "message": (
            f"Package '{package_spec}' installed, but {outcome.headline} — "
            "restored afterwards. Restart the agent."
        ),
    }


@router.post(
    "/api/features/{name}/enable",
    dependencies=[Depends(require_sovereign_host_lifecycle)],
)
async def enable_feature(request: Request, name: str) -> Dict[str, Any]:
    """
    Enable a loaded feature.

    Requires the sovereign principal (kestrel-sovereign#3234). The routed
    agent is whichever one the caller named in the path — the routing
    middleware pins it, the auth middleware applies no per-agent
    authorization, and the caller model carries no binding between a
    principal and an agent — so "the routed agent's own runtime" describes
    the blast radius of the call, not the caller's authority over it. An
    enable also re-runs ``initialize()``, which for an isolated feature can
    provision a venv with ``uv pip install``. The gate is a route dependency
    so the refusal precedes the feature lookup (no existence oracle).

    Runs the agent's canonical runtime *activation*
    (``KestrelAgent._activate_feature_runtime``) per member — the exact inverse
    of the disable teardown, so signal sources, wait providers, hooks, the A2A
    agent, and dynamic tools are all re-registered on the SAME loaded instance
    (kestrel-sovereign#2522). The endpoint owns only the group-transactional
    orchestration: enabling a package is all-or-nothing, so if any member fails
    to activate the already-activated members are soft-disabled again before the
    error surfaces. Per-member work is NOT duplicated here — it lives in the one
    canonical activation used by boot and the disable/enable rails alike.
    """
    agent = get_agent(request)
    # Config PATCH takes this mutex before its ingress fence and then queues on
    # CONVERSATION. Enable can reach an isolated setter while it owns that turn
    # boundary, so it must take the same outer mutex first; otherwise PATCH can
    # own ingress while enable owns CONVERSATION and both wait forever.
    async with _feature_config_update_lock(agent):
        return await _settle_feature_transition(
            agent,
            lambda: _enable_feature_locked(agent, name),
            feature_name=name,
            operation="enable",
        )


async def _enable_feature_locked(agent: object, name: str) -> Dict[str, Any]:
    """Enable a feature group while the agent's turn boundary is held."""

    from kestrel_sovereign.kestrel_agent import require_feature_lifecycle_integrity
    require_feature_lifecycle_integrity(agent)

    loaded = _get_loaded_features_or_404(agent, name)

    to_activate = tuple(
        feature
        for _class_name, feature in loaded
        if not bool(getattr(feature, "enabled", True))
    )
    try:
        prepared = agent._prepare_feature_contribution_transition(to_activate)
    except (Exception, asyncio.CancelledError, BaseExceptionGroup) as preparation_error:
        if is_execution_control_error(preparation_error):
            await _enter_feature_quarantine_safe_mode(
                agent, "Package enable preflight reported unresolved native control",
                preparation_error, features=to_activate,
            )
        raise
    if prepared.rejected:
        # A package enable is a GROUP transaction: its members go live together
        # or not at all. Silently enabling the survivors would hand back a
        # partially-live package reported as enabled — and indexing a rejected
        # member raised a bare KeyError, which names neither the feature nor
        # the reason (#2951).
        rejection = prepared.rejected[0]
        raise HTTPException(
            status_code=409,
            detail=(
                f"Feature '{rejection.feature_name}' cannot be enabled: "
                f"{rejection.reason}"
            ),
        )
    prepared_by_feature = {id(item.feature): item for item in prepared}
    activated: List[tuple[str, Any]] = []
    try:
        for class_name, feature in loaded:
            if bool(getattr(feature, "enabled", True)):
                # Already enabled — nothing to re-activate.
                continue
            await agent._activate_feature_runtime(
                feature,
                prepared_contributions=prepared_by_feature[id(feature)],
                notify_ready=False,
            )
            activated.append((class_name, feature))
    except (Exception, asyncio.CancelledError, BaseExceptionGroup) as opening:
        # Group transaction: roll the already-activated members back to the
        # disabled state (soft-toggle) so a partial package-enable never leaves
        # a mix of live and dead members.
        quarantine_error = None
        controls = [opening] if is_execution_control_error(opening) else []
        for class_name, feature in reversed(activated):
            try:
                await agent._unregister_feature_runtime(feature, unload=False)
            except (Exception, asyncio.CancelledError, BaseExceptionGroup) as cleanup_exc:
                if is_execution_control_error(cleanup_exc):
                    controls.append(cleanup_exc)
                logger.error(
                    "Enable rollback (re-disable) for feature '%s' reported %s; "
                    "quarantining surviving contributions",
                    class_name,
                    type(cleanup_exc).__name__,
                )
                quarantine_descriptor = inspect.getattr_static(
                    agent, "_quarantine_feature_contributions", None
                )
                if quarantine_descriptor is None:
                    quarantine_error = RuntimeError(
                        "package enable rollback contribution quarantine is unavailable"
                    )
                    continue
                try:
                    agent._quarantine_feature_contributions(feature)
                except (Exception, asyncio.CancelledError, BaseExceptionGroup) as quarantine_exc:
                    if is_execution_control_error(quarantine_exc):
                        controls.append(quarantine_exc)
                    quarantine_error = RuntimeError(
                        "package enable rollback contributions could not be quarantined"
                    )
            else:
                logger.info("Rolled back enable of feature '%s'", class_name)
        if quarantine_error is not None or controls:
            await _enter_feature_quarantine_safe_mode(
                agent,
                "Package enable rollback contribution quarantine failed; "
                "cognition is blocked until lifecycle integrity is restored",
                *controls,
            )
            # A disabled member must never retain prompt authority. Surface a
            # fixed error without chaining arbitrary feature cleanup details.
            raise quarantine_error from None
        raise

    # A ready hook may explicitly enter cognition. Keep that seam closed until
    # every package member has committed, otherwise the first hook can observe a
    # partially-enabled package generation while later members are still dead.
    for _class_name, feature in activated:
        await agent._notify_feature_runtime_ready(feature)

    return {
        "name": name,
        "features": [class_name for class_name, _ in loaded],
        "status": "enabled",
        "capabilities": compute_feature_capabilities(agent),
    }


async def _enter_feature_quarantine_safe_mode(agent: object, reason: str, *errors, features=()) -> None:
    """Latch cognition closed when contribution ownership cannot be repaired."""

    from kestrel_sovereign.kestrel_agent import enter_feature_lifecycle_safe_mode
    await enter_feature_lifecycle_safe_mode(agent, reason, *errors, features=features)


async def _fence_native_feature_recovery(agent: object, feature: object, *errors) -> None:
    """Recovery cannot replay config or READY across unresolved native control."""
    if not any(is_execution_control_error(error) for error in errors):
        return
    await _enter_feature_quarantine_safe_mode(
        agent, "Feature recovery requires retirement of the original native resources",
        *errors, features=(feature,),
    )


@router.post(
    "/api/features/{name}/disable",
    dependencies=[Depends(require_sovereign_host_lifecycle)],
)
async def disable_feature(request: Request, name: str) -> Dict[str, Any]:
    """
    Disable a loaded feature.

    Requires the sovereign principal, for the reason given on ``enable``
    (kestrel-sovereign#3234). A ``host_scope = true`` package is additionally
    refused outright, sovereign or not: such a feature participates in a
    host-wide protocol for every co-hosted agent (``RestartCoordinatorFeature``
    and the whole-host restart handshake), so switching it off on one agent
    degrades the host rather than that agent. Its own authority module guards
    its operations but could not guard its existence. Ordinary ``core = true``
    packages are the shipped baseline and stay per-agent toggles — a per-agent
    carve-out is a first-class concept (``[agents.<name>].features``). The
    refusal is one rule shared with the agent's own runtime disable and the
    persistent enablement delta, so the tool-driven ``feature_remove`` door
    declines exactly where this route answers 409.

    Runs the agent's canonical runtime *teardown*
    (``KestrelAgent._unregister_feature_runtime`` with ``unload=False``) per
    member, so a disabled feature has its signal sources, wait providers, hooks,
    A2A agent, and dynamic tools all detached — not just ``on_disable()`` +
    hooks (the old light path left ``task:`` / ``talon:`` wait providers and
    dispatcher sources live, kestrel-sovereign#2522). ``unload=False`` keeps the
    SAME instance loaded so ``/enable`` can re-activate it. The endpoint owns
    only the group-transactional orchestration: disabling a package is
    all-or-nothing, so if any member fails to tear down the members touched so
    far are re-activated before the error surfaces. Per-member cleanup is NOT
    duplicated here — it is the one canonical teardown boot rollback and runtime
    disable also use.
    """
    agent = get_agent(request)
    # A failed teardown re-activates the previous generation. Serialize that
    # possible config-bearing rollback with PATCH/enable before taking the turn
    # boundary so rollback cannot recreate their lock-order inversion.
    async with _feature_config_update_lock(agent):
        return await _settle_feature_transition(
            agent,
            lambda: _disable_feature_locked(agent, name),
            feature_name=name,
            operation="disable",
        )


async def _disable_feature_locked(agent: object, name: str) -> Dict[str, Any]:
    """Disable a feature group while the agent's turn boundary is held."""

    loaded = _get_loaded_features_or_404(agent, name)
    # One rule for every disable door (kestrel-sovereign#3234): mandatory
    # sovereignty features and host-scope features are refused here, in the
    # agent's own runtime disable, and in the persistent enablement delta.
    # ``_get_loaded_features_or_404`` resolves a bare class name without the
    # registry, so the rule is asked per class, not per package.
    refusals: Dict[str, List[str]] = {}
    for class_name, _feature in loaded:
        reason = feature_disable_refusal(class_name)
        if reason is not None:
            refusals.setdefault(reason, []).append(class_name)
    if refusals:
        raise HTTPException(
            status_code=409,
            detail="; ".join(
                f"{reason}: {', '.join(sorted(classes))}"
                for reason, classes in refusals.items()
            ),
        )

    # ``attempted`` records every member we STARTED to tear down (before the
    # call, so a member whose teardown raises is still rolled back). The
    # canonical teardown runs its independent cleanup unconditionally even on a
    # failing ``on_disable`` (#2522 P2), so a member that raised is left in a
    # torn-down state; rolling the whole group back re-activates it too.
    attempted: List[tuple[str, Any]] = []
    try:
        for class_name, feature in loaded:
            if not bool(getattr(feature, "enabled", True)):
                # Already disabled — nothing to tear down.
                continue
            attempted.append((class_name, feature))
            await agent._unregister_feature_runtime(feature, unload=False)
    except (Exception, asyncio.CancelledError, BaseExceptionGroup) as opening:
        await _restore_feature_group(
            agent,
            tuple(
                (class_name, feature, True)
                for class_name, feature in attempted
            ),
            operation="Disable",
            opening=opening,
        )
        raise

    return {
        "name": name,
        "features": [class_name for class_name, _ in loaded],
        "status": "disabled",
        "capabilities": compute_feature_capabilities(agent),
    }


async def _restore_feature_group(
    agent: object,
    attempted: tuple[tuple[str, Any, bool], ...],
    *,
    operation: str,
    opening: BaseException | None = None,
) -> None:
    """Best-effort restore of one prevalidated package feature generation."""

    enabled = tuple(
        feature for _class_name, feature, was_enabled in attempted if was_enabled
    )
    quarantine_failures = []
    quarantine_descriptor = inspect.getattr_static(
        agent, "_quarantine_feature_contributions", None
    )
    if quarantine_descriptor is not None:
        for class_name, feature, was_enabled in attempted:
            if not was_enabled:
                continue
            try:
                # A failed exact inverse leaves the retained declarative
                # generation active while the canonical teardown continues with
                # imperative cleanup. Withdraw those exact survivors before the
                # complete package generation is prepared again.
                agent._quarantine_feature_contributions(feature)
            except (Exception, asyncio.CancelledError, BaseExceptionGroup) as quarantine_exc:
                quarantine_failures.append(quarantine_exc)
                logger.error(
                    "%s rollback contribution quarantine for feature '%s' "
                    "reported %s",
                    operation,
                    class_name,
                    type(quarantine_exc).__name__,
                )

    if is_execution_control_error(opening) or quarantine_failures:
        await _enter_feature_quarantine_safe_mode(
            agent, f"{operation} rollback cannot reopen an uncertain original generation",
            opening, *quarantine_failures,
        )
        raise RuntimeError(f"{operation.lower()} rollback could not restore the complete feature generation") from None

    prepared_by_feature: Dict[int, Any] = {}
    if enabled:
        try:
            # Cross-feature setup before/after references are valid only as one
            # prospective set. Collect and preflight the complete rollback
            # generation once, then retain each exact per-feature item.
            prepared = agent._prepare_feature_contribution_transition(enabled)
            prepared_by_feature = {
                id(feature): item
                for feature, item in prepared.activatable(enabled)
            }
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as preparation_exc:
            if is_execution_control_error(preparation_exc):
                await _enter_feature_quarantine_safe_mode(
                    agent, f"{operation} rollback preparation reported native control",
                    preparation_exc,
                )
            logger.error(
                "%s rollback contribution batch preparation reported %s",
                operation,
                type(preparation_exc).__name__,
            )

    restored: List[tuple[str, Any]] = []
    restore_complete = len(prepared_by_feature) == len(enabled)

    # Preserve package activation order. Batch preflight already validated
    # forward references across the full set; passing each retained item keeps
    # per-feature activation from revalidating against a partial set.
    for class_name, feature, was_enabled in attempted:
        try:
            if not was_enabled:
                agent.features[class_name] = feature
                feature.enabled = False
            elif id(feature) in prepared_by_feature:
                await agent._activate_feature_runtime(
                    feature,
                    prepared_contributions=prepared_by_feature[id(feature)],
                    notify_ready=False,
                )
                restored.append((class_name, feature))
            else:
                restore_complete = False
                logger.error(
                    "%s rollback could not prepare enabled feature '%s'",
                    operation,
                    class_name,
                )
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as activation_exc:
            if is_execution_control_error(activation_exc):
                await _enter_feature_quarantine_safe_mode(
                    agent, f"{operation} rollback activation reported native control",
                    activation_exc,
                )
            restore_complete = False
            logger.error(
                "%s rollback re-activation for feature '%s' reported %s",
                operation,
                class_name,
                type(activation_exc).__name__,
            )
        else:
            logger.info(
                "Rolled back %s of feature '%s'",
                operation.lower(),
                class_name,
            )

    # Rollback is best-effort. Only open the cognition-capable ready seam when
    # the complete formerly-enabled generation is live again; a partial restore
    # must never advertise itself to hooks as an atomic package generation.
    if restore_complete and len(restored) == len(enabled):
        for _class_name, feature in restored:
            await agent._notify_feature_runtime_ready(feature)
        return

    await _enter_feature_quarantine_safe_mode(
        agent,
        f"{operation} rollback could not restore the complete feature "
        "generation; cognition is blocked until lifecycle integrity is restored",
    )
    raise RuntimeError(
        f"{operation.lower()} rollback could not restore the complete feature generation"
    ) from None


@router.post(
    "/api/features/{name}/remove",
    dependencies=[Depends(require_sovereign_host_lifecycle)],
)
async def remove_feature(request: Request, name: str) -> Dict[str, Any]:
    """
    Uninstall a feature package.

    Requires the sovereign principal, for the same reason as ``install``: the
    pip uninstall at the end of this reaches the shared interpreter every
    agent on the host runs from, so it is host administration and not the
    routed agent's own business (#3214). Guarded as a route dependency so
    the refusal precedes any lookup that would reveal package state.

    Runs the agent's canonical runtime *teardown*
    (``KestrelAgent._unregister_feature_runtime`` with ``unload=True``) per
    loaded member so removal drains EVERYTHING a live feature acquired — signal
    sources, ``task:`` / ``talon:`` wait providers, hooks, the A2A agent, owned
    background tasks / sleep hooks, AND promoted direct tools — then calls
    ``on_remove()`` for stored-data cleanup, then pip-uninstalls the package. The
    old path detached only hooks and set ``enabled=False``, leaving every other
    registration live; the promoted **direct tools** in particular stayed
    executable because tool resolution gates on the feature's ``enabled`` flag,
    not on membership of a still-registered tool map, so a "removed" feature's
    ``@tool`` methods remained callable until restart (kestrel-sovereign#2522
    P1).
    """
    agent = get_agent(request)

    pkg_info = get_package_for_feature(name) or _registry_info(agent, name)
    if pkg_info is None:
        raise HTTPException(status_code=404, detail=f"Feature '{name}' not found in registry")

    if pkg_info.core:
        raise HTTPException(status_code=400, detail="Cannot remove a core feature")

    # Mandatory sovereignty features must never be torn down / uninstalled: the
    # canonical teardown below (``unload=True``) would drop their signal sources,
    # wait providers, and A2A wiring, crippling the agent. Mirrors the /disable
    # guard (kestrel-sovereign#2522). Today every mandatory feature is already
    # blocked earlier (core members → 400, ``WaitFeature`` is absent from the
    # removable registry → 404), so this is defense in depth against a future
    # removable package that declares one — the guard fails closed rather than
    # relying on that coincidence.
    mandatory = sorted(
        class_name
        for class_name in pkg_info.features
        if class_name in MANDATORY_FEATURES
    )
    if mandatory:
        raise HTTPException(
            status_code=409,
            detail=(
                "Mandatory sovereignty features cannot be removed: "
                + ", ".join(mandatory)
            ),
        )

    # Runtime teardown, stored-data cleanup, and package removal are one owned
    # mutation.  The owned task acquires the turn boundary itself: hooks it
    # awaits may enter privacy-governed work without waiting on a lock held by
    # their HTTP parent.  The settlement helper still cancels a child that was
    # cancelled while QUEUED, and only shields it after acquisition.
    async with _feature_config_update_lock(agent):
        return await _settle_feature_transition(
            agent,
            lambda: _remove_feature_locked(agent, pkg_info),
            feature_name=name,
            operation="remove",
        )


async def _remove_feature_locked(
    agent: object,
    pkg_info: FeaturePackageInfo,
) -> Dict[str, Any]:
    """Remove one package while the agent's turn boundary remains held."""

    # Check if feature is loaded — drain its full runtime, then on_remove.
    features = getattr(agent, "features", {}) or {}
    loaded = [
        (
            class_name,
            features[class_name],
            bool(getattr(features[class_name], "enabled", True)),
        )
        for class_name in pkg_info.features
        if class_name in features
    ]
    attempted: List[tuple[str, Any, bool]] = []
    try:
        for class_name, feature, was_enabled in loaded:
            # Full canonical runtime teardown BEFORE uninstall — the SAME inverse
            # boot rollback and /disable use, not a hooks-only subset. ``unload=True``
            # drops the instance from ``agent.features`` once every registration is
            # drained (kestrel-sovereign#2522 P1).
            attempted.append((class_name, feature, was_enabled))
            await agent._unregister_feature_runtime(feature, unload=True)
    except (Exception, asyncio.CancelledError, BaseExceptionGroup) as opening:
        # Package removal has not crossed its irreversible on_remove/pip
        # boundary yet. Restore the complete group before propagating a hook
        # failure (including an internally-originated CancelledError).
        await _restore_feature_group(
            agent,
            tuple(attempted),
            operation="Remove",
            opening=opening,
        )
        raise

    for _class_name, feature, _was_enabled in loaded:
        # ``on_remove`` (stored-data cleanup) runs AFTER the runtime is fully
        # quiesced, but on the SAME still-referenced instance whose ``agent`` /
        # storage / config the teardown never touched — so unloading loses it no
        # feature state, and no still-live background task can race the deletion.
        await feature.on_remove()
        feature.enabled = False

    package_spec = pkg_info.package
    try:
        result = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-m", "pip", "uninstall", "-y", package_spec],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            logger.error(f"pip uninstall failed for {package_spec}: {result.stderr}")
            raise HTTPException(status_code=500, detail=f"Removal failed: {result.stderr[:500]}")
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Removal timed out")

    # The install recorded it in the host manifest (#4127); left there, the
    # next `kestrel update` or `feature sync` installs it again. Under the
    # install lock, which serialises every console edit of that file: this one
    # rewrites it, and an install's append landing between the read and the
    # write would be lost. The install never takes the config lock held here.
    from kestrel_sovereign.cli_features import FeatureForgetError, forget_feature_install

    try:
        async with _INSTALL_LOCK:
            await asyncio.to_thread(forget_feature_install, package_spec)
    except FeatureForgetError as exc:
        logger.error("unrecording %s failed: %s", package_spec, exc)
        raise HTTPException(status_code=500, detail=exc.describe())

    return {
        "status": "removed",
        "package": package_spec,
        "features": [class_name for class_name, _feature, _enabled in loaded],
        "message": f"Package '{package_spec}' uninstalled. Restart the agent to fully unload.",
    }


# ---------------------------------------------------------------------------
# Feature configuration endpoints
# ---------------------------------------------------------------------------


def _secret_field_names(schema: Optional[Dict[str, Any]]) -> set:
    """Return property names that hold secrets and must never be returned.

    A field is treated as a secret when the schema marks it ``writeOnly: true``
    or ``format: "password"`` (standard JSON Schema keywords — see
    ``docs/architecture/features/CONFIG_SCHEMA_UI_HINTS.md``).
    """
    if not schema:
        return set()
    properties = schema.get("properties", {})
    secrets = set()
    for key, prop in properties.items():
        if not isinstance(prop, dict):
            continue
        if prop.get("writeOnly") is True or prop.get("format") == "password":
            secrets.add(key)
    return secrets


@router.get("/api/features/{name}/config")
async def get_feature_config(request: Request, name: str) -> Dict[str, Any]:
    """Current configuration for a loaded feature.

    Secret fields (``writeOnly``/``format: password``) are never returned in
    plaintext. They are stripped from ``config`` and surfaced only as a boolean
    in ``secrets_set`` so the UI can show whether a value is already stored
    (write-only semantics).
    """
    agent = get_agent(request)
    feature = _get_feature_or_404(agent, name)

    config = await feature.get_config()
    schema = feature.config_schema

    secrets_set: Dict[str, bool] = {}
    secret_fields = _secret_field_names(schema)
    if secret_fields and isinstance(config, dict):
        config = dict(config)
        for key in secret_fields:
            secrets_set[key] = bool(config.get(key))
            config.pop(key, None)

    return {
        "name": name,
        "config": config,
        "config_schema": schema,
        "secrets_set": secrets_set,
        # PATCH on this path is sovereign-gated (#3234); the form reads this
        # to decide whether to offer Save at all.
        "can_manage_features": _caller_can_manage_features(request),
    }


@router.patch(
    "/api/features/{name}/config",
    dependencies=[Depends(require_sovereign_host_lifecycle)],
)
async def update_feature_config(
    request: Request,
    name: str,
    body: ConfigUpdateRequest,
) -> Dict[str, Any]:
    """
    Update feature configuration.

    Requires the sovereign principal (kestrel-sovereign#3234): a per-agent
    mutation of a caller-selected agent, and a second disable door — a
    config that fails reconciliation tears the feature down
    (``_disable_feature_after_config_reconciliation_failure``), so an
    ungated PATCH would let a non-sovereign caller do what ``disable`` now
    refuses.

    Validates against the feature's config_schema if available.

    Write-only secret fields omitted from the request body are preserved: the
    stored value is re-injected before validation/save, so the frontend can
    leave an unchanged secret out of the PATCH without clearing it.
    """
    agent = get_agent(request)

    # Snapshot -> setter -> context publication is serialized per tenant. A
    # host-wide mutex lets one slow out-of-tree setter block every other agent.
    # This narrow lock prevents same-agent rollback crossing while the owned
    # task below owns that agent's cognition boundary.
    async with _feature_config_update_lock(agent):
        feature = _get_feature_or_404(agent, name)
        async with _feature_config_ingress_fence(feature) as ingress_lease:
            return await _settle_feature_transition(
                agent,
                lambda: _update_feature_config_generation(
                    agent,
                    feature,
                    name,
                    body,
                    ingress_lease,
                ),
                feature_name=name,
                operation="configuration reconciliation",
            )


def _feature_config_update_lock(agent: object) -> asyncio.Lock:
    """Return the agent-scoped config reconciliation mutex."""

    lock = inspect.getattr_static(agent, "_feature_config_update_lock", None)
    if not isinstance(lock, asyncio.Lock):
        lock = asyncio.Lock()
        setattr(agent, "_feature_config_update_lock", lock)
    return lock


@asynccontextmanager
async def _feature_config_ingress_fence(feature: object):
    """Let an isolated feature drain ingress before the agent turn lock."""

    descriptor = inspect.getattr_static(
        feature, "config_transition_ingress_fence", None
    )
    if descriptor is None:
        yield None
        return
    fence = getattr(feature, "config_transition_ingress_fence")
    async with fence() as lease:
        yield lease


async def _update_feature_config_generation(
    agent: object,
    expected_feature: object,
    name: str,
    body: ConfigUpdateRequest,
    ingress_lease: object,
    *,
    merge_nonsecret: bool = False,
) -> Dict[str, Any]:
    """Mutate only the feature generation whose ingress was fenced."""

    current = _get_feature_or_404(agent, name)
    if current is not expected_feature:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Feature '{name}' changed while configuration was queued; "
                "retry against the current generation"
            ),
        )
    claim_descriptor = inspect.getattr_static(
        current, "claim_config_transition_ingress_fence", None
    )
    if ingress_lease is not None and claim_descriptor is not None:
        claim = getattr(current, "claim_config_transition_ingress_fence")
        if claim(ingress_lease) is not True:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Feature '{name}' changed while configuration was queued; "
                    "retry against the current generation"
                ),
            )
    try:
        return await _update_feature_config_locked(
            agent, current, name, body, merge_nonsecret=merge_nonsecret,
        )
    except IsolatedRuntimeConfigGenerationChanged:
        # A reload/recovery owner can move the isolated client after the
        # endpoint's initial lease claim but before the setter acquires the
        # lifecycle lock. The setter re-proves that generation under the lock
        # and raises this narrow retry condition before mutating config.
        raise HTTPException(
            status_code=409,
            detail=(
                f"Feature '{name}' changed while configuration was queued; "
                "retry against the current generation"
            ),
        ) from None


@asynccontextmanager
async def _agent_feature_config_transition(agent: object):
    """Share the agent's turn lock when that lifecycle surface is available."""

    # ``getattr`` alone fabricates arbitrary attributes on common test doubles.
    # Static lookup proves this is a surface the concrete agent actually owns.
    transition_descriptor = inspect.getattr_static(
        agent, "feature_config_transition", None
    )
    if transition_descriptor is None:
        yield
        return

    transition = getattr(agent, "feature_config_transition")
    async with transition():
        yield


async def _settle_feature_transition(
    agent: object,
    operation_factory: Callable[[], Awaitable[Any]],
    *,
    feature_name: str,
    operation: str,
    admission_timeout: float | None = None,
):
    """Finish one feature-state mutation before propagating cancellation.

    Feature lifecycle hooks and hosted setters may cross awaited boundaries
    after changing a context/tool generation. The owned child acquires
    ``CONVERSATION`` itself, so a hook that enters ``privacy_transition`` does
    not wait on its HTTP parent. Cancellation while the child is still QUEUED
    cancels it and performs no later mutation; after acquisition, cancellation
    waits for the child to commit or roll back before escaping.
    """

    loop = asyncio.get_running_loop()
    admitted: asyncio.Future[bool] = loop.create_future()

    async def own_transition():
        async with AsyncExitStack() as stack:
            async with asyncio.timeout(admission_timeout):
                await stack.enter_async_context(_agent_feature_config_transition(agent))
            # No suspension occurs between acquiring the boundary and this
            # handoff, so the parent cannot misclassify an acquired child as a
            # cancellable waiter.
            if not admitted.done():
                admitted.set_result(True)
            return await operation_factory()

    task = asyncio.create_task(own_transition())

    def mark_terminal_before_admission(_task):
        if not admitted.done():
            admitted.set_result(False)

    task.add_done_callback(mark_terminal_before_admission)
    pending_cancellation = None
    try:
        # The child sets ``admitted`` and carries on in the same event-loop
        # step, so this frame resumes only when the child first suspends —
        # possibly after the whole transition has run. A cancellation raised
        # here does not mean the child is still queued; ``admitted`` says
        # whether it is (#3506).
        await asyncio.shield(admitted)
    except asyncio.CancelledError as cancellation:
        pending_cancellation = cancellation
        if not admitted.done() or not admitted.result():
            task.cancel()

    outcome = await await_owned_task(
        task,
        pending_cancellation=pending_cancellation,
    )
    task.remove_done_callback(mark_terminal_before_admission)
    terminal = execution_terminal_error(outcome.error, outcome.cancellation)
    if terminal is not None and is_execution_control_error(terminal):
        # A caller disconnect is not stronger than the admitted child's
        # original authority/commit receipt. Ordinary package errors remain
        # sanitized below; do not chain or stringify their config bytes.
        raise terminal
    if outcome.cancellation is not None:
        if outcome.error is not None and not (
            isinstance(outcome.error, asyncio.CancelledError)
            and admitted.done()
            and not admitted.result()
        ):
            # Never stringify or chain an out-of-tree renderer/config
            # exception: it may contain secret config bytes.
            logger.error(
                "Feature '%s' %s failed after request cancellation (%s)",
                feature_name,
                operation,
                type(outcome.error).__name__,
            )
        raise outcome.cancellation from None
    if outcome.error is not None:
        raise outcome.error
    return outcome.result


async def _update_feature_config_locked(
    agent: object,
    feature: object,
    name: str,
    body: ConfigUpdateRequest,
    *,
    merge_nonsecret: bool = False,
) -> Dict[str, Any]:
    """Commit one config + rendered-context transition, or restore it.

    Feature tools read their live configuration while the prompt consumes a
    cached immutable context-clause snapshot.  Those two views must never be
    allowed to diverge merely because rendering the new snapshot failed.
    """

    from kestrel_sovereign.kestrel_agent import require_feature_lifecycle_integrity
    require_feature_lifecycle_integrity(agent)
    schema = feature.config_schema
    incoming = dict(body.config)
    previous = await feature.get_config()
    previous = dict(previous) if isinstance(previous, dict) else {}

    secret_fields = _secret_field_names(schema)
    if merge_nonsecret and secret_fields.intersection(incoming):
        raise HTTPException(status_code=422, detail="Write-only fields must use credential setup")
    atomic_secret_update = getattr(feature, "set_config_with_secret_preservation", None)
    has_atomic_secret_update = inspect.iscoroutinefunction(atomic_secret_update)
    commit_receipt = None
    refresh_context = getattr(agent, "refresh_feature_context_clauses", None)
    should_refresh = bool(getattr(feature, "enabled", True)) and callable(
        refresh_context
    )
    atomic_update = (secret_fields or merge_nonsecret) and has_atomic_secret_update
    if not atomic_update:
        if merge_nonsecret:
            incoming = {**previous, **incoming}
        if secret_fields:
            current = await feature.get_config()
            if isinstance(current, dict):
                for key in secret_fields:
                    if key not in incoming and key in current:
                        incoming[key] = current[key]

        if schema is not None:
            _validate_config(incoming, schema)

    try:
        if atomic_update:
            # Isolated hosted features preserve omitted write-only fields from the
            # same durable snapshot used by their transition CAS.  Reading here and
            # reinjecting later would let a stale replica overwrite a concurrent
            # credential rotation.
            commit_receipt = await atomic_secret_update(
                incoming,
                secret_fields,
                lambda effective: _validate_config(effective, schema)
                if schema is not None
                else None,
                **({"merge_existing": True} if merge_nonsecret else {}),
            )
        else:
            commit_receipt = await feature.set_config(incoming)
    except IsolatedRuntimeConfigGenerationChanged:
        # The exact generation changed before the setter could mutate it. Do
        # not run the ambiguous-commit reconciliation path below: this narrow
        # exception certifies that no stage or live hook was attempted.
        raise
    except (Exception, asyncio.CancelledError, BaseExceptionGroup) as setter_error:
        # A setter can durably mutate and then surface an internally-originated
        # CancelledError (or another late error). With no returned receipt its
        # commit status is ambiguous, so do not issue a blind rollback that may
        # overwrite a newer hosted generation. Republish from the authoritative
        # current config before the error leaves the turn boundary instead.
        await _fence_native_feature_recovery(agent, feature, setter_error)
        if should_refresh:
            try:
                await _refresh_feature_context(refresh_context, feature)
            except (Exception, asyncio.CancelledError, BaseExceptionGroup) as refresh_error:
                await _fence_native_feature_recovery(agent, feature, setter_error, refresh_error)
                await _disable_feature_after_config_reconciliation_failure(
                    agent, feature, name
                )
                raise RuntimeError(
                    "feature configuration state could not be reconciled with "
                    "context; the feature was disabled"
                ) from None
        raise

    if should_refresh:
        try:
            await _refresh_feature_context(refresh_context, feature)
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as refresh_error:
            await _fence_native_feature_recovery(agent, feature, refresh_error)
            try:
                rollback_descriptor = inspect.getattr_static(
                    feature, "rollback_config_transition", None
                )
                if rollback_descriptor is not None and commit_receipt is not None:
                    rollback = getattr(feature, "rollback_config_transition")
                    await rollback(commit_receipt)
                else:
                    await feature.set_config(previous)
                await _refresh_feature_context(refresh_context, feature)
            except (Exception, asyncio.CancelledError, BaseExceptionGroup) as rollback_error:
                await _fence_native_feature_recovery(agent, feature, refresh_error, rollback_error)
                # The old prompt bytes cannot safely coexist with a config we
                # failed to restore.  Canonical teardown removes both the
                # cached clauses and the feature's live tools before the error
                # leaves this request.
                await _disable_feature_after_config_reconciliation_failure(
                    agent, feature, name
                )
                raise RuntimeError(
                    "feature configuration and context refresh could not be "
                    "reconciled; the feature was disabled"
                ) from None
            raise

    if merge_nonsecret:
        # Chat needs a receipt, not a copy of the target agent's configuration.
        return {"name": name, "message": "Configuration updated"}
    updated = await feature.get_config()

    # Never echo secret values back to the client.
    if secret_fields and isinstance(updated, dict):
        updated = {k: v for k, v in updated.items() if k not in secret_fields}

    return {
        "name": name,
        "config": updated,
        "message": "Configuration updated",
    }


async def _refresh_feature_context(refresh_context, feature: object) -> None:
    """Await either the core synchronous refresh or an async test/host seam."""

    refreshed = refresh_context(feature)
    if inspect.isawaitable(refreshed):
        await refreshed


async def _disable_feature_after_config_reconciliation_failure(
    agent: object,
    feature: object,
    name: str,
) -> None:
    """Fail closed when live config and cached context cannot be reconciled."""

    teardown = getattr(agent, "_unregister_feature_runtime", None)
    quarantine_error = None
    controls = []
    if callable(teardown):
        try:
            deactivated = teardown(feature, unload=False)
            if inspect.isawaitable(deactivated):
                await deactivated
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as teardown_exc:
            if is_execution_control_error(teardown_exc):
                controls.append(teardown_exc)
            # Out-of-tree teardown errors may contain private config bytes. Log
            # only their type while preserving the fail-closed disabled state.
            logger.error(
                "Feature '%s' teardown reported %s after configuration "
                "reconciliation failed",
                name,
                type(teardown_exc).__name__,
            )
            quarantine_descriptor = inspect.getattr_static(
                agent, "_quarantine_feature_contributions", None
            )
            if quarantine_descriptor is None:
                quarantine_error = RuntimeError(
                    "feature contribution quarantine is unavailable"
                )
            else:
                try:
                    agent._quarantine_feature_contributions(feature)
                except (Exception, asyncio.CancelledError, BaseExceptionGroup) as quarantine_exc:
                    if is_execution_control_error(quarantine_exc):
                        controls.append(quarantine_exc)
                    quarantine_error = RuntimeError(
                        "feature contributions could not be quarantined"
                    )
    feature.enabled = False
    if quarantine_error is not None or controls:
        await _enter_feature_quarantine_safe_mode(
            agent,
            "Feature configuration contribution quarantine failed; "
            "cognition is blocked until lifecycle integrity is restored",
            *controls,
        )
        # Raise after leaving the teardown handler so a third-party exception
        # cannot survive in __context__ and leak private configuration bytes.
        raise quarantine_error from None


def _validate_config(config: Dict[str, Any], schema: Dict[str, Any]) -> None:
    """JSON Schema validation for feature config, as an HTTP concern.

    The rule itself is transport-neutral and shared with the host's declarative
    provisioning path (#3008); this converts its error at the HTTP seam so a
    sibling ValueError from somewhere else cannot masquerade as a 422.
    """
    try:
        validate_feature_config(config, schema)
    except FeatureConfigInvalid as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Skill discovery endpoints
# ---------------------------------------------------------------------------


@router.get("/api/features/{name}/skills")
async def get_feature_skills(request: Request, name: str) -> Dict[str, Any]:
    """
    Skills provided by a specific feature.

    Returns tools from the loaded feature instance if available, otherwise
    falls back to static skill declarations from the registry.
    """
    agent = get_agent(request)
    features = getattr(agent, "features", {})

    # If feature is loaded, return live tools
    feature = features.get(name)
    if feature is not None:
        tools = feature.get_tools()
        return {
            "feature": name,
            "skills": [_tool_to_dict(t) for t in tools],
            "count": len(tools),
            "source": "live",
        }

    # Fall back to registry declarations
    # Try by class name first, then by package short name
    pkg = get_package_for_feature(name)
    if pkg is not None:
        skills = [asdict(s) for s in pkg.skills]
        return {
            "feature": name,
            "skills": skills,
            "count": len(skills),
            "source": "registry",
        }

    # Try as package short name
    skills = get_skills_for_package(name)
    if skills:
        return {
            "feature": name,
            "skills": [asdict(s) for s in skills],
            "count": len(skills),
            "source": "registry",
        }

    raise HTTPException(status_code=404, detail=f"Feature '{name}' not found")


@router.get("/api/skills")
async def list_all_skills(
    request: Request,
    tag: Optional[str] = Query(None, description="Filter by skill tag"),
    category: Optional[str] = Query(None, description="Filter by skill category"),
) -> Dict[str, Any]:
    """
    All skills across all features, searchable by tag/category.

    Merges live tools from loaded features with static registry declarations
    for unloaded features.
    """
    agent = get_agent(request)
    features = getattr(agent, "features", {})
    seen_skill_names: set = set()
    results: List[Dict[str, Any]] = []

    # Live skills from loaded features
    for feature_name, feature in features.items():
        if not getattr(feature, "enabled", True):
            continue
        for tool in feature.get_tools():
            skill = _tool_to_dict(tool)
            skill["feature"] = feature_name
            skill["source"] = "live"

            if tag and tag not in (skill.get("category", ""),):
                # Check tool parameters or skip — tags aren't on live tools
                pass
            if category and skill.get("category", "") != category:
                continue

            results.append(skill)
            seen_skill_names.add(skill["name"])

    # Static registry skills for unloaded features
    enabled = _get_enabled_class_names(agent)
    registry = get_registry(enabled_class_names=enabled)

    for info in registry.values():
        # Skip features already represented by live tools
        if set(info.features) & enabled:
            continue
        for skill_info in info.skills:
            if skill_info.name in seen_skill_names:
                continue
            if tag and tag not in skill_info.tags:
                continue
            if category and skill_info.category != category:
                continue
            skill_dict = asdict(skill_info)
            skill_dict["feature"] = info.name
            skill_dict["source"] = "registry"
            results.append(skill_dict)
            seen_skill_names.add(skill_info.name)

    return {"skills": results, "count": len(results)}


@router.get("/api/skills/{skill_id}/schema")
async def get_skill_schema(request: Request, skill_id: str) -> Dict[str, Any]:
    """
    OpenAI function-calling schema for a specific skill.

    Returns the skill in the format expected by LLM function-calling APIs.
    """
    agent = get_agent(request)
    features = getattr(agent, "features", {})

    # Search loaded features for this skill
    for feature_name, feature in features.items():
        for tool in feature.get_tools():
            if tool.schema.name == skill_id:
                schema = tool.schema
                return {
                    "type": "function",
                    "function": {
                        "name": schema.name,
                        "description": schema.description,
                        "parameters": schema.parameters,
                    },
                    "feature": feature_name,
                }

    # Check registry for static declaration
    all_skills = get_all_skills()
    for skill in all_skills:
        if skill.name == skill_id:
            return {
                "type": "function",
                "function": {
                    "name": skill.name,
                    "description": skill.description,
                    "parameters": {},
                },
                "source": "registry",
            }

    raise HTTPException(status_code=404, detail=f"Skill '{skill_id}' not found")
