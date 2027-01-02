"""Signal source for inbound channel messages."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

from kestrel_sdk.channels import ChannelMessage, MessageDirection, VerifiedSender
from kestrel_sdk.signals import (
    AttentionPolicy,
    RateLimit,
    RedactionPolicy,
    Signal,
    SignalMode,
    SourceRegistration,
    Trust,
    Urgency,
    Visibility,
)

SOURCE_NAME = "channel.message"
MAX_CHANNEL_SESSION_ID_BYTES = 256
# A selector-visible marker limits the durable cognition consumer to new
# cursor-owning ingress events.  It prevents registration during upgrade from
# backfilling every historic channel row into a fresh cognition turn.
DURABLE_COGNITION_MARKER = "_durable_cognition"
DURABLE_COGNITION_MARKER_VALUE = "channel-v1"
# The cursor-owning channel consumer is a Core contract rather than a
# feature-instance detail: durable redelivery recovery must be able to name
# this exact consumer without broadening delivery to other subscriptions.
DURABLE_COGNITION_CONSUMER_ID = "core.channel-cognition-v1"
EMAIL_CURSOR_EVENT_PREFIX = "core:email-cursor:"
# A non-cognitive Telegram disposition (malformed transport input or an
# authenticated care-only acknowledgement) retains its canonical bot/update
# identity. Its selected delivery is completed as a durable terminal receipt
# before the provider cursor advances. Valid care content is sanitized and
# remains available to already-registered workflow observers, not cognition.
DURABLE_TERMINAL_MARKER = "_durable_terminal"
DURABLE_TERMINAL_MARKER_VALUE = "channel-terminal-v1"
DURABLE_TERMINAL_CONSUMER_ID = "core.channel-terminal-v1"
PROMPT_TEMPLATE = (
    Path(__file__).resolve().parents[2]
    / "prompts"
    / "signals"
    / "channel_message.md"
)
#: The prompt for a message whose sender the host resolved to the Sovereign
#: (#4586). The dispatcher chooses it from its own resolution, never from the
#: signal: a producer cannot select it.
VERIFIED_SOVEREIGN_PROMPT_TEMPLATE = PROMPT_TEMPLATE.with_name(
    "channel_message_verified_sovereign.md"
)
#: Payload key carrying the adapter's transport proof. Present only when the
#: message itself carries a ``VerifiedSender``; it is a proof, not a verdict.
VERIFIED_SENDER_KEY = "verified_sender"


def _cap_text(value: str, limit: int = 2000) -> str:
    text = "".join(ch for ch in value if ch.isprintable() or ch in "\n\t")
    if len(text) > limit:
        return text[:limit] + "...(truncated)"
    return text


def _cap_metadata_value(value: Any, limit: int = 500) -> str:
    return _cap_text("" if value is None else str(value), limit)


def _channel_schema(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError(f"channel payload must be a dict, got {type(payload).__name__}")
    for key in ("channel_type", "sender", "recipient", "content", "message_id"):
        if key not in payload:
            raise ValueError(f"channel payload missing required key: {key}")
        if not isinstance(payload[key], str):
            raise ValueError(f"channel payload {key} must be a string")
    metadata = payload.get("metadata", {})
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("channel payload metadata must be a dict")
    if VERIFIED_SENDER_KEY in payload:
        # Refuses a malformed record or one carrying anything but the proof.
        VerifiedSender.from_dict(payload[VERIFIED_SENDER_KEY])
    return payload


def channel_payload_verified_sender(payload: Any) -> VerifiedSender | None:
    """The transport proof a channel signal's payload carries, or ``None``."""

    if not isinstance(payload, dict) or payload.get(VERIFIED_SENDER_KEY) is None:
        return None
    return VerifiedSender.from_dict(payload[VERIFIED_SENDER_KEY])


def channel_prompt_payload(payload: dict) -> dict:
    """The payload a channel turn's prompt shows the model.

    It never shows the adapter's proof. The proof is evidence for the host to
    resolve, not a verdict: a turn whose sender resolved to nobody must not be
    shown a field named ``verified_sender``. The prompt for a verified
    Sovereign names the sender from the host's resolution instead. The signal
    keeps the proof for resolution and durable replay.
    """

    return {key: value for key, value in payload.items() if key != VERIFIED_SENDER_KEY}


def _channel_sanitize(payload: dict) -> dict:
    payload = dict(payload)
    for key, limit in (
        ("message_id", 128),
        ("channel_type", 80),
        ("sender", 200),
        ("recipient", 200),
        ("content", 4000),
    ):
        if isinstance(payload.get(key), str):
            payload[key] = _cap_text(payload[key], limit)
    metadata = payload.get("metadata") or {}
    payload["metadata"] = {
        _cap_text(key, 80): _cap_metadata_value(value)
        for key, value in metadata.items()
        if isinstance(key, str)
    }
    if VERIFIED_SENDER_KEY in payload:
        # Re-emit only the validated proof's own fields; it is already bounded.
        payload[VERIFIED_SENDER_KEY] = VerifiedSender.from_dict(
            payload[VERIFIED_SENDER_KEY]
        ).to_dict()
    return payload


def _channel_redact(payload: dict) -> str:
    channel = payload.get("channel_type", "<missing>")
    if channel == "email" and payload.get(DURABLE_COGNITION_MARKER) == DURABLE_COGNITION_MARKER_VALUE:
        # Cursor outcomes may be written by a resident delivery after the
        # ingress privacy scope has ended. Keep these audits metadata-only.
        return "channel=email"
    sender = payload.get("sender", "<missing>")
    content = payload.get("content", "") or ""
    if len(content) > 120:
        content = content[:120] + "...(truncated)"
    return f"channel={channel} sender={sender} content={content!r}"


def email_cursor_event_ids(
    agent_id: str, binding: tuple[str, str], raw_key: str,
) -> tuple[str, tuple[str, ...]]:
    """Return a stable scoped locator and the prior release's lookup keys.

    The locator is separate from the keyed equality proof for attaching live
    input. Changing data protection cannot change the identity of a notice.
    """
    from kestrel_sovereign.security.encryption import MasterKeyNotConfiguredError, get_agent_key

    envelope = json.dumps((agent_id, binding, raw_key), separators=(",", ":")).encode()
    current = EMAIL_CURSOR_EVENT_PREFIX + "v2:"
    previous = EMAIL_CURSOR_EVENT_PREFIX + "v1:"
    source_id = current + hashlib.sha256(current.encode() + envelope).hexdigest()
    material = previous.encode() + envelope
    old_keyless = previous + hashlib.sha256(material).hexdigest()
    try:
        key = get_agent_key(agent_id, "conversations")
    except MasterKeyNotConfiguredError:
        return source_id, (old_keyless,)
    return source_id, (old_keyless, previous + hmac.new(key, material, hashlib.sha256).hexdigest())


def build_channel_message_registration() -> SourceRegistration:
    return SourceRegistration(
        name=SOURCE_NAME,
        schema=_channel_schema,
        default_mode=SignalMode.COGNITION,
        allowed_modes=frozenset({SignalMode.COGNITION}),
        prompt_template=PROMPT_TEMPLATE,
        trust=Trust.UNTRUSTED,
        sanitizer=_channel_sanitize,
        rate_limit=RateLimit(per_minute=30, per_hour=300),
        coalescing_window=timedelta(seconds=2),
        attention_policy=AttentionPolicy(),
        resources=frozenset(),
        allow_self_loops=False,
        log_redaction=RedactionPolicy(
            summarize=_channel_redact,
            store_raw_trusted=False,
            redact_caller_identifier=True,
        ),
        retention_days=14,
    )


def validate_channel_session_id(session_id: str | None) -> str | None:
    """Validate opaque host-selected correlation; it conveys no authority."""
    if session_id is None:
        return None
    if (
        type(session_id) is not str
        or not session_id
        or session_id != session_id.strip()
        or not session_id.isprintable()
        or len(session_id.encode("utf-8")) > MAX_CHANNEL_SESSION_ID_BYTES
    ):
        raise ValueError("channel session identity must be nonempty, printable and bounded")
    return session_id


def build_signal_for_channel_message(
    message: ChannelMessage,
    target_agent: str,
    *,
    durable_cognition: bool = False,
    session_id: str | None = None,
) -> Signal:
    """Build one normalized channel signal.

    The durable-cognition marker selects the delivery that backs the receipt
    for a producer with a negotiated cursor acknowledgement contract.

    ``session_id`` is explicit host-owned correlation, never inferred from
    message metadata. It does not promote visibility or source trust. A host
    must independently authorize its choice before calling this builder.
    """
    if message.direction != MessageDirection.INBOUND:
        raise ValueError("channel message signals require an inbound message")
    session_id = validate_channel_session_id(session_id)
    payload = {
        "message_id": message.id,
        "channel_type": message.channel_type,
        "sender": message.sender,
        "recipient": message.recipient,
        "content": message.content,
        "metadata": message.metadata,
    }
    if message.verified_sender is not None:
        # The proof travels with the event; who the sender is gets decided by
        # the host when the turn is dispatched, against the record as it is then.
        payload[VERIFIED_SENDER_KEY] = message.verified_sender.to_dict()
    if durable_cognition:
        payload[DURABLE_COGNITION_MARKER] = DURABLE_COGNITION_MARKER_VALUE
    return Signal(
        source=SOURCE_NAME,
        kind="inbound",
        mode=SignalMode.COGNITION,
        payload=payload,
        target_agent=target_agent,
        session_id=session_id,
        visibility=Visibility.USER_VISIBLE,
        caller=message.sender,
        urgency=Urgency.NORMAL,
        dedupe_key=f"{message.channel_type}:{message.id}",
    )


__all__ = [
    "MAX_CHANNEL_SESSION_ID_BYTES",
    "validate_channel_session_id",
    "DURABLE_COGNITION_CONSUMER_ID",
    "DURABLE_COGNITION_MARKER",
    "DURABLE_COGNITION_MARKER_VALUE",
    "DURABLE_TERMINAL_CONSUMER_ID",
    "DURABLE_TERMINAL_MARKER",
    "DURABLE_TERMINAL_MARKER_VALUE",
    "PROMPT_TEMPLATE",
    "SOURCE_NAME",
    "VERIFIED_SENDER_KEY",
    "VERIFIED_SOVEREIGN_PROMPT_TEMPLATE",
    "build_channel_message_registration",
    "build_signal_for_channel_message",
    "channel_payload_verified_sender",
    "channel_prompt_payload",
]
