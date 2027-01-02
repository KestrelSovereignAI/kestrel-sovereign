"""Safe storage resolvers for feature-internal persistence access.

Feature tables are intentionally internal infrastructure. When an agent is
privacy-wrapped, features should use the raw storage object supplied by the
agent rather than touching deprecated PrivacyEnforcingStorage passthrough
properties, which emit warnings and bypass the privacy API by accident.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from kestrel_sovereign.features.security.permissions import PermissionStore

_MISSING = object()


def _is_mock_object(value: Any) -> bool:
    return type(value).__module__ == "unittest.mock"


def _instance_attr(value: Any, name: str) -> Any:
    try:
        attrs = vars(value)
    except TypeError:
        return _MISSING
    return attrs.get(name, _MISSING)


def _safe_attr(value: Any, name: str) -> Any:
    """Read an attribute without invoking properties or MagicMock fabrication."""
    if value is None:
        return None

    instance_value = _instance_attr(value, name)
    if instance_value is not _MISSING:
        return instance_value

    if _is_mock_object(value):
        return None

    try:
        static_value = inspect.getattr_static(value, name)
    except AttributeError:
        return None

    if isinstance(static_value, property):
        return None

    return getattr(value, name, None)


def _safe_privacy_config(value: Any) -> Any:
    """Read ``privacy_config`` without fabricating MagicMock attributes.

    Unlike raw storage handles such as ``db``, ``privacy_config`` is a
    side-effect-free property on real agents and PrivacyEnforcingStorage.
    """
    instance_value = _instance_attr(value, "privacy_config")
    if instance_value is not _MISSING:
        return instance_value

    if value is None or _is_mock_object(value):
        return None

    try:
        inspect.getattr_static(value, "privacy_config")
    except AttributeError:
        return None

    return getattr(value, "privacy_config", None)


class AgentIdentityUnavailable(RuntimeError):
    """The agent has no usable DID, so nothing can be scoped to it."""


def resolve_scoped_agent_did(agent: Any) -> str:
    """The DID every self-scoped read and write of this agent is bound to.

    The guard for the sites that scope a shared table to the calling agent
    and route through it: the consent log and audit anchors (#3229/#3230),
    the hosted permission store and wellness checkpoints,
    observability (#3215), the ``!tasks`` command, and since #3246 the
    native operator task inbox's recipient (``endpoints/task_inbox``),
    the native outbound sender (``features/peers``),
    the inbound-scope gate's recipient (``a2a/inbound_authorization``),
    the standalone native publication owner (``a2a/native_standalone``),
    the artifact and visual custody owners (``features/artifacts`` and
    ``features/visual_computer``),
    the task feature's own durable identity, the task wait provider's
    ownership check, the pre-turn state sections, the restart
    status-events route, (#3240) the feature-route mount owner's
    stable identity across a reload, the turn-start Hold latch's own
    scope (``hold/enforcement.py``), and (#3164) the host Hold door's latch
    target, which must address exactly the row turn-start reads —
    a latch written against any other identity is never read by anything
    — (#3169) the peer Stop recipient's own Stop address, and (#3168) the
    holder a descendant Hold is set under by the spawn feature. The owner
    whose Workflows runs the Morning Signal reports is not among them: that
    is :func:`resolve_workflow_owner_did` (#3533).
    They had drifted — one gated on truthiness alone,
    so a non-string truthy value was bound as a query parameter; the task
    routes and the inbound-scope gate read ``agent_id`` before ``did``; the
    cancel route tried the task manager's ``host_agent_id`` first; creation
    fell back to the display name and then ``"unknown"``. That list is
    hand-written too, so ``test_every_routed_site_is_named_here`` in the
    same test module holds the set of modules that call this guard.

    The sites that still resolve an agent's identity inline are not listed
    here: four review rounds found a hand-written list wrong four times.
    Those that read BOTH identity attributes off one object — an ``or``
    chain, a nested default, a candidate tuple, a two-name loop — are
    enumerated, with a reason each, by
    ``tests/unit/test_scoped_agent_did_guard.py::
    test_every_inline_did_resolution_is_a_known_exception``, which scans the
    package for those shapes and fails when one appears or disappears. A
    single-attribute copy (``getattr(agent, "did", …)`` plus its own type
    check, or a scope taken from a manager's ``host_agent_id``) is NOT in
    that scan. The other-table copies #3251 named (the reflection-status
    route, the wait reconciler, the scheduler's notice retention sweep, the
    restart coordinator, the artifact host feature (``features/artifacts``),
    the memory reflection hook, the scheduler liveness
    check, and the service-key resolver) are routed here. Before adding a
    copy of either kind, route through here; if a site genuinely cannot,
    register it in that test with its reason.

    A missing, empty, or non-string DID is "cannot be scoped", never
    "unscoped": the caller refuses (a store that gates on ``if agent_id:``
    turns an empty string into every agent's rows). A plain read, not the
    module's mock-safe one: the agent protocol declares ``did`` and an
    implementation may back it with a property, which ``_safe_attr`` would
    refuse; a MagicMock's fabricated attribute is not a string and is
    refused by the type check regardless.
    """
    did = getattr(agent, "did", None)
    if not isinstance(did, str) or not did:
        raise AgentIdentityUnavailable("agent identity unavailable")
    return did


def resolve_audit_binding(agent: Any, did: str) -> tuple[PermissionStore | None, str]:
    """Bind both the input log and its derived records to the same owner.

    Standalone anchors and checkpoints keep their existing DID key. Hosted
    records use the store's durable owner scope, so a later user of the same
    DID cannot read an earlier owner's records. Never open a replacement
    database to serve a read when the security feature is absent.
    """
    from kestrel_sovereign.execution_custody import ExecutionAuthorityError
    from kestrel_sovereign.features.security.permissions import PermissionStore

    if did != resolve_scoped_agent_did(agent):
        raise ExecutionAuthorityError("audit owner changed")
    features = _safe_attr(agent, "features") or {}
    security = features.get("SecurityFeature") or features.get("Security")
    store = _safe_attr(security, "permission_store")
    if store is None:
        if PermissionStore.requires_host_scope(agent):
            raise ExecutionAuthorityError("hosted audit store unavailable")
        return None, did
    if not isinstance(store, PermissionStore):
        raise ExecutionAuthorityError("invalid audit store")
    store.require_owner(agent)
    return store, store.owner_scope if store.owner_scope is not None else did


def resolve_workflow_owner_did(identity: Any) -> Optional[str]:
    """The DID that owns an agent's durable Workflows runs, or ``None``.

    ``identity`` is the agent's runtime ``AgentIdentity`` (``agent.identity``).
    The legacy DID when it has one, otherwise the signing DID: a rotated agent
    keeps the ``did:pkh`` its persisted runs were stamped with, and a
    born-hybrid agent, which never had a legacy DID, owns its runs under its
    ``did:web``. kestrel-feature-workflows stamps ``started_by_did`` with this
    DID and claims runs by it, so a reader of those runs must scope by it too.

    This is not :func:`resolve_scoped_agent_did`. An agent rotated onto its
    successor ``did:web`` is constructed with that DID as ``agent.did``, while
    its runs stay under the legacy one (#3533).

    ``None`` when there is no identity, or when the DID it yields is empty or
    not a string: such an agent owns no runs, and the caller refuses.
    """
    owner_did = getattr(identity, "legacy_did", None) or getattr(
        identity, "signing_did", None
    )
    return owner_did if isinstance(owner_did, str) and owner_did else None


def resolve_feature_database(agent: Any) -> Optional[Any]:
    """Resolve the database handle a feature should use for its own tables.

    Resolution order:
    1. ``agent._raw_storage.db`` when available.
    2. ``agent.storage._storage.db`` for privacy-wrapped storage.
    3. Explicit ``database``, ``db``, or ``_db`` attributes on unwrapped test
       or legacy storage objects, without invoking deprecated wrapper properties.
    """
    raw_storage = _safe_attr(agent, "_raw_storage")
    db = _safe_attr(raw_storage, "db")
    if db is not None:
        return db

    storage = _safe_attr(agent, "storage")
    wrapped_storage = _safe_attr(storage, "_storage")
    db = _safe_attr(wrapped_storage, "db")
    if db is not None:
        return db

    for name in ("database", "db", "_db"):
        db = _safe_attr(storage, name)
        if db is not None:
            return db

    return None


def resolve_conversation_store(agent: Any) -> Optional[Any]:
    """Resolve the agent's conversation store for read-only diagnostics.

    Same order as :func:`resolve_feature_database`, so a privacy-wrapped
    agent's deprecated ``storage.conversation`` passthrough (which logs a
    warning on every access) is never touched.
    """
    raw_storage = _safe_attr(agent, "_raw_storage")
    store = _safe_attr(raw_storage, "conversation")
    if store is not None:
        return store

    storage = _safe_attr(agent, "storage")
    wrapped_storage = _safe_attr(storage, "_storage")
    store = _safe_attr(wrapped_storage, "conversation")
    if store is not None:
        return store

    return _safe_attr(storage, "conversation")


def resolve_agent_privacy_config(agent: Any) -> Optional[Any]:
    """Resolve the active privacy config without MagicMock fabrication."""
    config = _safe_privacy_config(agent)
    if config is not None:
        return config

    storage = _safe_attr(agent, "storage")
    config = _safe_privacy_config(storage)
    if config is not None:
        return config

    raw_storage = _safe_attr(agent, "_raw_storage")
    return _safe_privacy_config(raw_storage)


def email_cursor_privacy_enabled(agent: Any) -> bool:
    """The email cursor contract is available only under NORMAL policy."""
    from kestrel_sovereign.privacy import PrivacyMode, privacy_mode_to_config

    mode = _safe_attr(agent, "_privacy_mode")
    if isinstance(mode, PrivacyMode):
        return mode is PrivacyMode.NORMAL
    config = resolve_agent_privacy_config(agent)
    return config is None or config == privacy_mode_to_config(PrivacyMode.NORMAL)


def hides_persisted_user_content(agent: Any) -> bool:
    """True when persisted user-authored content must not be read or written.

    Covers every volatile privacy mode whose policy forbids durable persistence:
    EPHEMERAL (``is_ephemeral``), ISOLATED (``uses_temp_storage``), AND
    DEIDENTIFIED (``requires_deidentification`` — raw user content never
    persists; only pipeline output with its evidence artifact does, through
    ``PrivacyEnforcingStorage.store_deidentified_records``). Omitting the
    DEIDENTIFIED check let the Save feature
    write user content to ``saved_items`` while volatile, inconsistent with the
    graph wrapper and consolidator gates that do cover it (#2672 live-path
    bypass).
    """
    return config_hides_persisted_user_content(resolve_agent_privacy_config(agent))


def config_hides_persisted_user_content(config: Any) -> bool:
    """:func:`hides_persisted_user_content` for one privacy config.

    For a caller that holds the privacy wrapper itself and must read its
    config rather than the agent's (#4155).
    """
    if config is None:
        return False
    is_ephemeral = getattr(config, "is_ephemeral", None)
    uses_temp_storage = getattr(config, "uses_temp_storage", None)
    requires_deidentification = getattr(config, "requires_deidentification", None)
    return bool(
        (callable(is_ephemeral) and is_ephemeral())
        or (callable(uses_temp_storage) and uses_temp_storage())
        or (callable(requires_deidentification) and requires_deidentification())
    )


def resolve_feature_conversation_store(agent: Any) -> Optional[Any]:
    """Resolve the raw conversation store without touching wrapper properties."""
    raw_storage = _safe_attr(agent, "_raw_storage")
    conversation = _safe_attr(raw_storage, "conversation")
    if conversation is not None:
        return conversation

    storage = _safe_attr(agent, "storage")
    wrapped_storage = _safe_attr(storage, "_storage")
    conversation = _safe_attr(wrapped_storage, "conversation")
    if conversation is not None:
        return conversation

    return _safe_attr(storage, "conversation")
