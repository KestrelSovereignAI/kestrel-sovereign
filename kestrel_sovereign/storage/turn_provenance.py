"""Who opened a turn, as recorded on the row that opened it (#3654).

Every turn opens with one ``user`` row. The agent writes that row's provenance
into its metadata, and :func:`turn_opener_metadata` is the one spelling every
opening writer uses (the non-streaming and streaming turn bodies and the
bootstrap discovery flow):

* a signal wake carries ``signal_wake = {"source", "mode"}``, as the
  dispatcher hands it to ``process_input`` (#2204). The turn belongs to the
  agent's own autonomous chain, except a ``channel.message`` wake: a message a
  person sent on a channel reaches the agent that way (#3653).
* every other turn was sent to the agent, by a person in the console, or by a
  client acting for one (an API caller, a parent agent delegating a task). It
  carries ``turn_opener = "person"``.

The store reads this back when a turn arrives with no session
(:func:`latest_turn_opened_by_person`): it joins the newest session only when a
person with matching attribution opened its latest turn. The person stamp
still supports older callers that supply no principal. An API-key caller with
a named principal needs an attributed opener to join implicitly.

What counts as a person's turn at all is not decided here.
:func:`~kestrel_sovereign.storage.session_grouping.is_human_turn` is the one
definition, shared with the conversation list (#3653); this module adds only
the demand for positive evidence on top of it.

The reply that closes a wake's turn records its provenance too (#3655): the
``assistant`` row carries ``signal_wake_reply = <signal id>``, so the row that
holds one wake's reply can be found by that wake rather than by position. The
``signal_completed`` event carries the row's id (:class:`WakeReplyReceipt`), and
the chat console loads the full reply from it instead of showing the event's
capped summary as the reply.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

from kestrel_sovereign.storage.session_grouping import (
    is_human_turn,
    opens_turn,
    signal_wake_source,
)
from kestrel_sovereign.storage.session_id_column import SESSION_ID_KEY

#: Metadata key a non-wake turn's opening row is stamped with.
TURN_OPENER_KEY = "turn_opener"

#: The value of :data:`TURN_OPENER_KEY` for a turn sent to the agent.
PERSON_OPENER = "person"

#: How many of the agent's newest rows are searched for the row that opened a
#: session's latest turn.
#:
#: Turns are serialized per agent (the turn lifecycle owns CONVERSATION), so
#: the rows newer than a turn's opening row are that turn's own, at most an
#: operator notice and the reply, plus any non-turn rows (a system notice, a
#: compaction marker) written meanwhile. This window is far deeper than that.
#: A session whose opening row lies outside it cannot be classified, and is
#: not joined.
LATEST_TURN_SCAN_ROWS = 50

#: Metadata key the ``assistant`` row replying to a signal wake is stamped
#: with. Its value is the wake's signal id.
SIGNAL_WAKE_REPLY_KEY = "signal_wake_reply"

#: Metadata key a turn's opening row records its verified sender under (#4586):
#: the principal, standing, channel, scheme and method the host resolved.
TURN_SENDER_KEY = "sender"

_request_session_principal: ContextVar[str | None] = ContextVar(
    "kestrel_request_session_principal", default=None
)


@contextmanager
def request_session_principal_scope(principal: str | None):
    """Carry the authenticated principal into HTTP session pre-resolution."""
    token = _request_session_principal.set(principal)
    try:
        yield
    finally:
        _request_session_principal.reset(token)


def request_session_principal() -> str | None:
    return _request_session_principal.get()


def turn_sender_attribution(metadata: dict[str, Any]) -> dict[str, str] | None:
    """Read the public attribution facts from an opening row."""
    sender = metadata.get(TURN_SENDER_KEY)
    fields = ("principal", "standing", "channel", "scheme", "method")
    if not isinstance(sender, dict) or not all(
        isinstance(sender.get(key), str) and sender[key] for key in fields
    ):
        return None
    return {key: sender[key] for key in fields}


@dataclass
class WakeReplyReceipt:
    """Which stored row holds the reply to one signal wake (#3655).

    The dispatcher hands one to ``process_input`` for a COGNITION wake. The
    turn stamps its reply row with ``signal_id`` and records that row's id in
    ``message_id``. It stays ``None`` when the reply was not stored (a privacy
    mode that keeps nothing durable, a turn that ended before replying) or
    when the row could not be read back.
    """

    signal_id: str
    message_id: Optional[int] = None


def wake_reply_metadata(signal_id: str) -> Dict[str, Any]:
    """The provenance a wake's reply row is persisted with.

    Returns a new dict on every call, so a caller may merge it into its own.
    """
    return {SIGNAL_WAKE_REPLY_KEY: signal_id}


def turn_opener_metadata(
    signal_wake: Optional[Dict[str, Any]],
    *,
    sender: Any = None,
) -> Dict[str, Any]:
    """The provenance a turn's opening ``user`` row is persisted with.

    ``signal_wake`` is what the dispatcher passed to ``process_input`` for a
    signal wake, and ``None`` for a turn that was sent to the agent. ``sender``
    is the turn's own resolved sender
    (:func:`~kestrel_sovereign.verified_senders.current_turn_sender`): a
    verified one is recorded under :data:`TURN_SENDER_KEY`, an unverified one
    records nothing. Returns a new dict on every call, so a caller may add its
    own keys to it.
    """
    attribution = sender.attribution() if sender is not None else None
    extra = {TURN_SENDER_KEY: attribution} if attribution is not None else {}
    if signal_wake:
        return {"signal_wake": signal_wake, **extra}
    return {TURN_OPENER_KEY: PERSON_OPENER, **extra}


def opened_by_person(role: Optional[str], metadata: Dict[str, Any]) -> bool:
    """Whether a row says, positively, that a person opened its turn.

    The row must be a human turn (:func:`is_human_turn`, the definition the
    conversation list shares), and it must carry the evidence: a wake from a
    person's channel message names its source in its own ``signal_wake`` tag,
    and every other person's turn carries the ``turn_opener`` stamp. An
    autonomous ``signal_wake`` tag wins over any stamp beside it. A row with
    neither mark (written before the tag existed, or by a writer that never
    recorded who opened its turn) is not evidence of a person.
    """
    if not is_human_turn(role, metadata):
        return False
    if signal_wake_source(metadata) is not None:
        return True  # a person's message, by is_human_turn's own sources
    return metadata.get(TURN_OPENER_KEY) == PERSON_OPENER


def latest_turn_opened_by_person(
    rows: Iterable[Tuple[Optional[str], Any]],
    session_id: str,
    *,
    principal: str | None = None,
) -> bool:
    """Whether ``session_id``'s latest turn was opened by a person.

    ``rows`` are ``(role, metadata)`` pairs as stored, newest first. The walk
    looks for the row that opened the session's latest turn: replies, system
    rows and operator-signal notices belong to a turn without opening it (see
    :func:`opens_turn`), and rows filed under another session are not this
    session's. The latest row of an autonomous chain is usually the agent's
    reply to a wake, so classifying the literal latest row would misread it.

    The opening row's own metadata decides, through :func:`opened_by_person`.
    Anything else is ``False`` too: a metadata document that cannot be read
    (it may be the opening row, filed under this session), or no opening row
    in ``rows``. Without positive evidence of a person's turn the caller starts
    a fresh session rather than falling back to timing.
    """
    for role, raw in rows:
        if raw is None or raw == "":
            continue  # files under no session, so not this session's opener
        if isinstance(raw, dict):
            metadata = raw
        else:
            try:
                metadata = json.loads(raw)
            except (TypeError, ValueError):
                return False
            if not isinstance(metadata, dict):
                return False
        if metadata.get(SESSION_ID_KEY) != session_id:
            continue
        if not opens_turn(role, metadata):
            continue
        if not opened_by_person(role, metadata):
            return False
        sender = turn_sender_attribution(metadata)
        if sender is not None:
            return sender["principal"] == principal
        if TURN_SENDER_KEY in metadata:
            return False
        return principal is None
    return False
