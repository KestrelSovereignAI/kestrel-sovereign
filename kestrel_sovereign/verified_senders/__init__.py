"""Verified senders: who sent a message, as the host decides it (#4585).

See :mod:`.record` for the host's Sovereign identity record, :mod:`.resolution`
for how a proved sender resolves to a principal, and :mod:`.standing` for the
per-turn sender carrier.
"""

from .record import (
    SENDER_IDENTITIES_PATH_ENV,
    SOVEREIGN_PRINCIPAL,
    SenderIdentityRecordError,
    SenderIdentityRecordPathError,
    configured_sender_identities_path,
    agent_owned_record_roots,
    refuse_agent_owned_record_path,
)
from .resolution import (
    CHANNEL_SENDER_SCHEMES,
    AgentMetadataRecordAnnouncements,
    SenderIdentityResolver,
    SenderResolution,
    SenderStanding,
    announce_record_change,
    host_record_delegates_sovereign_key,
    relayed_sender,
    show_record_change_on_turn,
    channel_accepts_sender_scheme,
    registered_sender_scheme,
)
from .standing import bind_turn_sender, current_turn_sender, open_turn_sender

__all__ = [
    "CHANNEL_SENDER_SCHEMES",
    "AgentMetadataRecordAnnouncements",
    "SENDER_IDENTITIES_PATH_ENV",
    "SOVEREIGN_PRINCIPAL",
    "SenderIdentityRecordError",
    "SenderIdentityRecordPathError",
    "SenderIdentityResolver",
    "SenderResolution",
    "SenderStanding",
    "announce_record_change",
    "host_record_delegates_sovereign_key",
    "relayed_sender",
    "show_record_change_on_turn",
    "bind_turn_sender",
    "configured_sender_identities_path",
    "current_turn_sender",
    "open_turn_sender",
    "agent_owned_record_roots",
    "refuse_agent_owned_record_path",
    "channel_accepts_sender_scheme",
    "registered_sender_scheme",
]
