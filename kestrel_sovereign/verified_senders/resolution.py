"""Who sent a channel message, as the host decides it (#4585, #4586).

A channel adapter proves a sender (:class:`~kestrel_sdk.channels.VerifiedSender`);
the host resolves that proof to one of three outcomes and never lets the
adapter choose:

* :attr:`SenderStanding.SOVEREIGN` — the Sovereign identity record lists the
  proved identity as the Sovereign of the agent's pinned trust root. The turn
  it opens is told its message is the Sovereign's and who sent it; it is
  still a channel turn, with no API key and no console behind it.
* :attr:`SenderStanding.PRINCIPAL` — the record lists it as another known
  principal. It is attributed by name; its standing is still untrusted until
  the Sovereign decides otherwise (S4b).
* :attr:`SenderStanding.UNVERIFIED` — anything else: no proof, no record, a
  malformed record, no section bound to the agent's pinned Sovereign, an
  unlisted identity, one listed under two principals, or a record the
  Sovereign has not yet been shown.

A record verifies a sender only once the Sovereign has been shown it. A change
to the record is shown on the Sovereign's next API-key turn, and only there:
a sender whose standing comes from the record cannot vouch for the record
(:func:`announce_record_change`). Until then the changed record verifies
nobody, so whoever edits it cannot use the edit before the Sovereign sees it.

Which adapter may prove which identity scheme is also the host's decision
(:data:`CHANNEL_SENDER_SCHEMES`). The isolated runtime passes only that scheme
to ``ChannelMessage.from_dict``, keyed by the installed runtime's distribution
and the channel type it bridged; every other ingress deserialized from outside
the process calls ``from_dict`` without it, so the SDK strips the record.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Optional, Protocol

from kestrel_sdk.channels import VerifiedSender
from packaging.utils import canonicalize_name

from kestrel_sovereign.auth import (
    AuthMethod,
    CallerContext,
    normalize_api_key,
)
from kestrel_sovereign.execution_custody import is_execution_control_error
from kestrel_sovereign.security.sovereign_key import sovereign_key_fingerprints

from .record import (
    API_KEY_SCHEME,
    SOVEREIGN_PRINCIPAL,
    SenderIdentity,
    SenderIdentityRecord,
    SenderIdentityRecordError,
    SenderIdentityRecordMissing,
    SovereignSection,
    agent_owned_record_roots,
    configured_sender_identities_path,
    read_sender_identity_record,
    refuse_agent_owned_record_path,
)

logger = logging.getLogger(__name__)

#: The identity scheme the host registers for each pair of installed runtime
#: distribution and bridged channel type. The distribution is the host's own
#: knowledge (installed package metadata, ``InstalledFeatureRuntime``); the
#: channel type alone is not, because the isolated child names it in its own
#: ``channel`` capability. Keying on both means a runtime that merely claims a
#: channel type proves nothing for it. Email is registered by the slice that
#: defines its proof (DMARC with aligned DKIM, #4536); until then an email
#: record is stripped.
CHANNEL_SENDER_SCHEMES: Mapping[tuple[str, str], str] = MappingProxyType(
    {("kestrel-channel-telegram", "telegram"): "telegram"}
)


def registered_sender_scheme(
    *, distribution: Optional[str], channel_type: Optional[str]
) -> Optional[str]:
    """The scheme the host registered for this runtime and channel, or ``None``.

    ``distribution`` must be the installed runtime's distribution as the host
    resolved it, never a value the child or a payload supplies.
    """

    if not isinstance(distribution, str) or not isinstance(channel_type, str):
        return None
    return CHANNEL_SENDER_SCHEMES.get(
        (str(canonicalize_name(distribution)), channel_type)
    )


def channel_accepts_sender_scheme(channel_type: Optional[str], scheme: str) -> bool:
    """Whether any registered runtime may prove ``scheme`` on ``channel_type``.

    A consistency bound for a signal already past ingress, where the runtime
    that produced it is no longer known. It is not the ingress guard: that is
    :func:`registered_sender_scheme`, which also requires the runtime.
    """

    return any(
        registered_channel == channel_type and registered_scheme == scheme
        for (_, registered_channel), registered_scheme in CHANNEL_SENDER_SCHEMES.items()
    )


class SenderStanding(str, Enum):
    """The three outcomes of resolving a sender."""

    SOVEREIGN = "sovereign"
    PRINCIPAL = "principal"
    UNVERIFIED = "unverified"


@dataclass(frozen=True)
class SenderResolution:
    """What the host decided about the sender who opened one turn.

    ``channel`` is the host-registered channel type. ``scheme`` and
    ``method`` come from the adapter's proof and are ``None`` when there was
    none. ``principal`` is set only for a verified outcome.
    """

    standing: SenderStanding
    channel: str
    scheme: Optional[str] = None
    method: Optional[str] = None
    principal: Optional[str] = None

    def __post_init__(self) -> None:
        if type(self.standing) is not SenderStanding:
            raise TypeError("standing must be a SenderStanding")
        verified = self.standing is not SenderStanding.UNVERIFIED
        if verified != (self.principal is not None):
            raise ValueError("a principal is named exactly when the sender is verified")
        if self.standing is SenderStanding.SOVEREIGN and self.principal != SOVEREIGN_PRINCIPAL:
            raise ValueError("a Sovereign sender resolves to the Sovereign principal")
        if self.standing is SenderStanding.PRINCIPAL and self.principal == SOVEREIGN_PRINCIPAL:
            raise ValueError("a non-Sovereign principal cannot be named the Sovereign")
        if verified and (self.scheme is None or self.method is None):
            raise ValueError("a verified sender names the scheme and method that proved it")

    @property
    def verified(self) -> bool:
        return self.standing is not SenderStanding.UNVERIFIED

    @property
    def is_sovereign(self) -> bool:
        """Whether the host resolved this sender to the Sovereign.

        It decides what the turn's prompt tells the model: that the message is
        the Sovereign's own, and who sent it. It confers no authority the
        channel turn lacks: no API key, no console approver, no root key.
        """

        return self.standing is SenderStanding.SOVEREIGN

    def attribution(self) -> Optional[dict[str, str]]:
        """The facts a verified turn's opening row and provenance record."""

        if not self.verified:
            return None
        return {
            "principal": self.principal,
            "standing": self.standing.value,
            "channel": self.channel,
            "scheme": self.scheme,
            "method": self.method,
        }


@dataclass(frozen=True)
class SenderRecordState:
    """One read of the record, as it applies to one agent.

    ``marker`` identifies the record's content for change detection:
    ``sha256:<digest>`` for a well-formed record, ``missing`` when there is
    none and ``unusable`` otherwise. ``section`` is ``None`` whenever the
    record verifies nobody for this agent, and ``reason`` then says why.
    """

    path: str
    marker: str
    section: Optional[SovereignSection] = None
    reason: Optional[str] = None
    record: Optional[SenderIdentityRecord] = field(default=None, repr=False)

    def conflicts_with_sovereign_key(self, configured_key: str) -> bool:
        return self.record is not None and record_delegates_sovereign_key(
            self.record, configured_key
        )


def record_delegates_sovereign_key(
    record: SenderIdentityRecord, configured_key: str
) -> bool:
    """Whether ``record`` lists the Sovereign's own key under another principal."""

    return any(
        record.delegates_api_key(SenderIdentity(API_KEY_SCHEME, fingerprint))
        for fingerprint in sovereign_key_fingerprints(configured_key)
    )


def host_record_delegates_sovereign_key(
    configured_key: str, *, environ: Optional[Mapping[str, str]] = None
) -> bool:
    """Whether the host's record lists the Sovereign's key under another principal.

    The Sovereign's key is then refused on every route: whoever presents it
    may be the principal the record names, so no turn can be attributed to the
    Sovereign by it (#4613). This is a fact about the host's one record file,
    so it is read here, once for the host, and never through one agent's view
    of it. An agent's resolver drops a record that agent could write, or one
    with no section for its pinned Sovereign; either would make the answer
    depend on which agent a request names, or on whether that agent is loaded
    yet.

    A record that is missing or cannot be read lists no principal, so no other
    principal can hold any key: there is nothing to attribute the Sovereign's
    key to, and it is the Sovereign's, as it was before records existed.

    Synchronous file I/O: an event-loop caller runs it in a worker thread.
    """

    try:
        record = read_sender_identity_record(
            configured_sender_identities_path(environ=environ)
        )
    except SenderIdentityRecordError:
        return False
    return record_delegates_sovereign_key(record, configured_key)


def api_key_sender(caller: CallerContext | None) -> SenderResolution | None:
    """Attribute an API turn using the original authenticated caller."""
    if caller is None or not caller.is_sovereign or caller.auth_method is not AuthMethod.API_KEY:
        return None
    return SenderResolution(
        SenderStanding.PRINCIPAL if caller.delegated_api_key else SenderStanding.SOVEREIGN,
        channel="api",
        scheme=API_KEY_SCHEME,
        method=API_KEY_SCHEME,
        principal=caller.delegated_principal if caller.delegated_api_key else SOVEREIGN_PRINCIPAL,
    )


#: Channel of a turn relayed by a gateway through the bridge (#4631).
RELAYED_CHANNEL = "bridge"


def relayed_sender() -> SenderResolution:
    """The sender of a message a gateway relays for someone else.

    A gateway authenticates with its own key, which proves who carried the
    message, not who wrote it. The turn is therefore unverified: it records
    no attribution, joins no principal's session, and cannot put a changed
    sender record in force (#4631).
    """

    return SenderResolution(SenderStanding.UNVERIFIED, RELAYED_CHANNEL)


def _is_sovereign_api_key_turn(sender: SenderResolution | None) -> bool:
    return sender is not None and sender.is_sovereign and sender.scheme == API_KEY_SCHEME


class SenderRecordAnnouncements(Protocol):
    """Where the record marker last shown to the Sovereign is kept, per agent."""

    async def last_shown(self) -> Optional[str]:
        """The marker last shown to the Sovereign, or ``None`` if never."""

    async def record_shown(self, marker: str) -> None:
        """Record that the Sovereign has been shown ``marker``."""


#: ``agent_metadata`` key holding the record marker last shown to the Sovereign.
ANNOUNCED_MARKER_KEY = "sender_identity_record_marker"


class AgentMetadataRecordAnnouncements:
    """The shown marker, in the agent's ``agent_metadata`` table.

    The marker is a digest of host configuration, not user content, so it is
    kept in every privacy mode: a record the Sovereign was shown in a volatile
    session stays shown.
    """

    def __init__(self, db: Any, agent_id: str) -> None:
        self._db = db
        self._agent_id = agent_id

    async def last_shown(self) -> Optional[str]:
        rows = await self._db.fetchall(
            "SELECT value FROM agent_metadata WHERE agent_id = ? AND key = ?",
            (self._agent_id, ANNOUNCED_MARKER_KEY),
        )
        return rows[0][0] if rows else None

    async def record_shown(self, marker: str) -> None:
        await self._db.execute(
            """
            INSERT OR REPLACE INTO agent_metadata (agent_id, key, value, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (self._agent_id, ANNOUNCED_MARKER_KEY, marker, datetime.now(timezone.utc)),
        )


class SenderIdentityResolver:
    """Resolve verified senders for one agent against the host record.

    The record is re-read on every use (in a worker thread), so an edit takes
    effect, fails closed, and is logged the first time anything consults it.
    It verifies a sender only when it is the record the Sovereign was last
    shown (``announcements``); a changed record verifies nobody until then.
    """

    def __init__(
        self,
        *,
        agent_name: str,
        agent_did: str,
        storage_path: Optional[str],
        announcements: SenderRecordAnnouncements,
        identity_export_dir: Optional[Path] = None,
        trust_root_path: Optional[str] = None,
        environ: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._agent_name = agent_name
        self._agent_did = agent_did
        self._storage_path = storage_path
        self.announcements = announcements
        self._identity_export_dir = identity_export_dir
        self._trust_root_path = trust_root_path
        self._environ = environ
        self._logged: Optional[tuple[str, Optional[str], bool]] = None
        self._logged_unshown: Optional[str] = None

    def _agent_owned(self, env: Mapping[str, str]) -> list[tuple[str, Path]]:
        """The agent's own writable roots, resolved as configuration validation
        resolves them (:func:`agent_owned_record_roots`)."""

        if not self._storage_path:
            return []
        return agent_owned_record_roots(
            data_dir=Path(self._storage_path).parent,
            identity_export_override=self._identity_export_dir,
            env=env,
        )

    def _computer_use_policy(self):
        from kestrel_sovereign.features.computer_use.policy import (
            load_computer_use_config,
            path_policy_from_config,
        )

        return path_policy_from_config(load_computer_use_config(self._storage_path))

    def _read_state(self) -> SenderRecordState:
        # Imported here: the constitution package imports the agent runtime,
        # which imports this package.
        from kestrel_sovereign.constitution.grants import sovereign_document_fingerprint
        from kestrel_sovereign.constitution.trust_root import (
            SovereignTrustRootError,
            load_sovereign_trust_root,
        )

        env = os.environ if self._environ is None else self._environ
        try:
            path = configured_sender_identities_path(environ=env)
        except SenderIdentityRecordError as error:
            return SenderRecordState(path="<unconfigured>", marker="unusable", reason=str(error))
        try:
            policy = self._computer_use_policy()
            refuse_agent_owned_record_path(
                path,
                agent=self._agent_name,
                agent_owned=self._agent_owned(env),
                computer_use_allow=policy.allow,
                computer_use_deny=policy.deny,
            )
            record = read_sender_identity_record(path)
        except SenderIdentityRecordMissing as error:
            return SenderRecordState(path=str(path), marker="missing", reason=str(error))
        except SenderIdentityRecordError as error:
            return SenderRecordState(path=str(path), marker="unusable", reason=str(error))
        marker = f"sha256:{record.sha256}"
        try:
            document = load_sovereign_trust_root(
                explicit_path=self._trust_root_path,
                environ=env,
                agent_dids=frozenset({self._agent_did}),
            )
        except SovereignTrustRootError as error:
            return SenderRecordState(
                path=str(path),
                marker=marker,
                record=record,
                reason=f"this agent has no usable pinned Sovereign identity document ({error})",
            )
        section = record.section_for(
            did=document["id"], document_sha256=sovereign_document_fingerprint(document)
        )
        if section is None:
            return SenderRecordState(
                path=str(path),
                marker=marker,
                record=record,
                reason=(
                    "the record has no section bound to this agent's pinned "
                    "Sovereign identity document (its DID and fingerprint)"
                ),
            )
        return SenderRecordState(path=str(path), marker=marker, section=section, record=record)

    def _log(self, state: SenderRecordState) -> None:
        env = os.environ if self._environ is None else self._environ
        sovereign_key = normalize_api_key(env.get("KESTREL_API_KEY"))
        sovereign_conflict = bool(
            sovereign_key and state.conflicts_with_sovereign_key(sovereign_key)
        )
        key = (state.marker, state.reason, sovereign_conflict)
        if key == self._logged:
            return
        previous = self._logged
        self._logged = key
        changed = previous is not None and previous[0] != state.marker
        prefix = (
            f"Sender identity record for agent {self._agent_name} changed "
            f"({previous[0]} -> {state.marker})"
            if changed
            else f"Sender identity record for agent {self._agent_name}: {state.marker}"
        )
        if sovereign_conflict:
            logger.warning(
                "Sender identity record %s lists KESTREL_API_KEY under a delegated or "
                "ambiguous principal. The configured Sovereign key is refused.",
                state.path,
            )
        if state.record is not None and state.record.conflicted_api_keys:
            logger.warning(
                "Sender identity record %s assigns API keys to more than one principal. "
                "The conflicting keys are refused.",
                state.path,
            )
        if state.section is None:
            logger.warning(
                "%s at %s; every channel sender is unverified: %s",
                prefix, state.path, state.reason,
            )
            return
        logger.info(
            "%s at %s; %d identities bound to Sovereign %s",
            prefix, state.path, len(state.section.principals), state.section.did,
        )
        if state.section.ambiguous:
            logger.warning(
                "Sender identity record %s lists %d identities under more than one "
                "principal; each verifies nobody",
                state.path, len(state.section.ambiguous),
            )

    async def refresh(self) -> SenderRecordState:
        """Read the record now, log its digest if it changed, and return it."""

        state = await asyncio.to_thread(self._read_state)
        self._log(state)
        return state

    async def _record_was_shown(self, state: SenderRecordState) -> bool:
        if await self.announcements.last_shown() == state.marker:
            return True
        if self._logged_unshown != state.marker:
            self._logged_unshown = state.marker
            logger.warning(
                "Sender identity record for agent %s (%s) has not been shown "
                "to the Sovereign yet. Channel senders and delegated API keys "
                "are unverified until the Sovereign's own API-key turn shows it.",
                self._agent_name, state.marker,
            )
        return False

    async def api_key_principal(self, fingerprint: str, state: SenderRecordState) -> str | None:
        """Resolve a fingerprint against this agent's current, announced record."""
        if state.section is None or state.record is None:
            return None
        identity = SenderIdentity(API_KEY_SCHEME, fingerprint)
        if identity in state.record.conflicted_api_keys:
            return None
        principal = state.section.principal_for(identity)
        if principal in (None, SOVEREIGN_PRINCIPAL) or not await self._record_was_shown(state):
            return None
        return principal

    async def resolve(
        self, verified_sender: Optional[VerifiedSender], *, channel_type: str
    ) -> SenderResolution:
        """Resolve one proved sender; anything short of a match is unverified."""

        if verified_sender is None:
            return SenderResolution(SenderStanding.UNVERIFIED, channel_type)
        if type(verified_sender) is not VerifiedSender:
            raise TypeError("a sender is resolved only from an exact VerifiedSender")
        unverified = SenderResolution(
            SenderStanding.UNVERIFIED,
            channel_type,
            scheme=verified_sender.scheme,
            method=verified_sender.method,
        )
        if verified_sender.scheme == API_KEY_SCHEME:
            return unverified
        state = await self.refresh()
        if state.section is None or not await self._record_was_shown(state):
            return unverified
        principal = state.section.principal_for(
            SenderIdentity(verified_sender.scheme, verified_sender.identity)
        )
        if principal is None:
            logger.info(
                "Channel sender on %s proved by %s is not one principal in the "
                "sender identity record; it is unverified",
                channel_type, verified_sender.method,
            )
            return unverified
        return SenderResolution(
            SenderStanding.SOVEREIGN
            if principal == SOVEREIGN_PRINCIPAL
            else SenderStanding.PRINCIPAL,
            channel_type,
            scheme=verified_sender.scheme,
            method=verified_sender.method,
            principal=principal,
        )


#: ``operator_signal_sources`` entry of the notice that shows a change.
SOURCE_SENDER_IDENTITY_RECORD = "operator.sender_identity_record"


def _change_notice(state: SenderRecordState, previous: Optional[str]) -> str:
    lines = [
        "<operator_notice>",
        "The sender identity record changed. It decides which channel senders "
        "and delegated API keys are verified. This notice puts the record in force.",
        f"Record: {state.path}",
        f"Before: {previous or 'not seen before'}",
        f"Now: {state.marker}",
    ]
    if state.section is None:
        lines.append(f"It verifies nobody for this agent: {state.reason}")
    lines.append(
        "Tell the Sovereign about this change. If they did not make it, the "
        "host configuration has been edited by someone else."
    )
    lines.append("</operator_notice>")
    return "\n".join(lines)


async def announce_record_change(
    agent: Any, resolver: SenderIdentityResolver, *, session_id: Optional[str]
) -> bool:
    """Show the Sovereign, in this turn's session, a record change since last shown.

    Only a turn whose own sender is the Sovereign by API key may see the
    notice and so put a changed record in force. It asks the turn's sender,
    not the HTTP caller: a gateway relaying someone else's message carries the
    Sovereign's key, but its turn's sender is the relayed one (#4631). A
    channel sender's standing comes from the record itself, so a sender the
    record verifies, even as the Sovereign, never consumes it: otherwise
    whoever edited the record could add their own identity and be the one
    shown the change. On any other turn this does nothing.

    The notice is a persisted operator-notice row, so the chat pane shows it
    and the model reads it. The marker is recorded only after the row is
    written; a failed write leaves the change to be shown on the Sovereign's
    next API-key turn. Returns whether a notice was written.
    """

    from .standing import current_turn_sender

    if not _is_sovereign_api_key_turn(current_turn_sender()):
        return False
    state = await resolver.refresh()
    previous = await resolver.announcements.last_shown()
    if previous == state.marker:
        return False
    shown = previous is not None or state.marker != "missing"
    if shown:
        content = _change_notice(state, previous)
        await agent.privacy_agent.add_conversation(
            "user",
            content,
            metadata={
                "sent_form": True,
                "operator_signal": True,
                "operator_signal_sources": [SOURCE_SENDER_IDENTITY_RECORD],
                "operator_signal_fallback": False,
            },
            session_id=session_id,
            rendered_content=content,
        )
    await resolver.announcements.record_shown(state.marker)
    return shown


async def show_record_change_on_turn(agent: Any, *, session_id: Optional[str]) -> None:
    """Show the Sovereign a sender identity record change from inside a turn.

    Both turn paths (``process_input`` and streaming) call this immediately
    before reading the history their model call is built from, so only a turn
    that reaches the model marks a change as shown; a turn that ends earlier
    (a rejected prompt, a ``!command``, bootstrap) never does. An agent with no
    sender identity resolver has no record to show. A failure is logged and
    leaves the change to be shown on the Sovereign's next such turn, with the
    changed record verifying nobody meanwhile; it never fails the turn.
    """

    resolver = getattr(agent, "sender_identity_resolver", None)
    if resolver is None:
        return
    try:
        await announce_record_change(agent, resolver, session_id=session_id)
    except Exception as error:  # noqa: BLE001 - tamper evidence never fails a turn
        if is_execution_control_error(error):
            raise
        logger.error(
            "Could not show the Sovereign a sender identity record change "
            "(%s); it will be shown on their next turn",
            type(error).__name__,
        )


__all__ = [
    "ANNOUNCED_MARKER_KEY",
    "CHANNEL_SENDER_SCHEMES",
    "SOURCE_SENDER_IDENTITY_RECORD",
    "AgentMetadataRecordAnnouncements",
    "SenderIdentityResolver",
    "SenderRecordAnnouncements",
    "SenderRecordState",
    "SenderResolution",
    "SenderStanding",
    "announce_record_change",
    "channel_accepts_sender_scheme",
    "registered_sender_scheme",
    "show_record_change_on_turn",
]
