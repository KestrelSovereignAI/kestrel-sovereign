"""The sender of the live turn, from that turn's opener only (#4586).

A turn's sender is never a property of its session. The turn lifecycle binds
this carrier unconditionally when a turn starts, to the
:class:`~kestrel_sovereign.verified_senders.resolution.SenderResolution` its
opener supplied, or to ``None``. Nothing a previous turn bound survives into
the next one: an unverified message joining a thread a verified Sovereign turn
opened inherits nothing, and neither does a turn started from inside another.

The sender decides the turn's attribution and what its prompt tells the model.
It grants no authority the turn does not already have.
"""

from __future__ import annotations

import contextvars
from contextlib import AbstractContextManager, contextmanager
from typing import Iterator, Optional

from kestrel_sovereign.auth import CallerContext, current_caller_context
from kestrel_sovereign.turn_scope import turn_scoped

from .resolution import SenderResolution, SenderStanding, api_key_sender

_TURN_SENDER: contextvars.ContextVar[Optional[SenderResolution]] = contextvars.ContextVar(
    "kestrel_turn_sender", default=None
)


def current_turn_sender() -> Optional[SenderResolution]:
    """The resolved sender of the live turn, or ``None`` when none opened it."""

    return _TURN_SENDER.get()


def turn_author(
    caller: Optional[CallerContext], sender: Optional[SenderResolution],
) -> Optional[CallerContext]:
    """``caller``, if it wrote a turn whose sender is ``sender``; else ``None``.

    A key proves the carrier, never the author (rv-bridge-authority-1). The
    caller wrote the turn exactly when the turn's sender is the one its own
    credential resolves to: none for a console login, the key holder for an
    API key. So a Sovereign key whose turn has another sender, a relayed one
    (#4631), a channel-verified one or none at all, wrote nothing in it.
    """

    return caller if sender == api_key_sender(caller) else None


def turn_may_ask_the_sovereign() -> bool:
    """Whether the live turn may raise a request for the Sovereign to decide.

    Only a turn its caller wrote may ask: the turn's sender is the one the
    bound caller's own credential resolves to (rv-bridge-authority-2, (a)).
    A relayed turn, one with an unverified sender and one with no caller
    raise nothing; they are refused and pointed at the direct path. Senders
    a channel proves (#4585 S1, (b)) are not admitted here until a channel
    slice lands, so they are refused too.
    """

    return turn_author(current_caller_context(), current_turn_sender()) is not None


def describe_turn_sender(sender: Optional[SenderResolution]) -> str:
    """Who opened a turn, in words a person deciding a request can read.

    A request raised in a turn travels to the Sovereign without the turn
    itself, so it must say whose turn it was: a change asked for in a relayed
    or unverified turn reads as the Sovereign's own otherwise.
    """

    if sender is None:
        return "no resolved sender (a console login, or a scheduled, signal or internal turn)"
    if sender.standing is SenderStanding.SOVEREIGN:
        who = "the Sovereign"
    elif sender.standing is SenderStanding.PRINCIPAL:
        who = f"principal {sender.principal}"
    else:
        who = "an unverified sender"
    proof = f", verified by {sender.scheme} {sender.method}" if sender.verified else ""
    return f"{who} on channel {sender.channel}{proof}"


@contextmanager
def _turn_sender_scope(sender: Optional[SenderResolution]) -> Iterator[None]:
    if sender is not None and type(sender) is not SenderResolution:
        raise TypeError("a turn sender must be a host SenderResolution or None")
    token = _TURN_SENDER.set(sender)
    try:
        yield
    finally:
        _TURN_SENDER.reset(token)


def open_turn_sender(
    sender: Optional[SenderResolution],
) -> AbstractContextManager[None]:
    """Publish the sender of the turn being entered, or explicitly none.

    The turn entry points call this unconditionally. On an API turn the
    invocation owns a fresh caller binding, which supplies its sender.
    """

    return _turn_sender_scope(sender if sender is not None else api_key_sender(current_caller_context()))


def bind_turn_sender(
    sender: Optional[SenderResolution],
) -> AbstractContextManager[None]:
    """Re-present a captured turn sender on a foreign task of the same turn.

    This is the carrier's ``bind``; only the turn scope calls it. A turn entry
    point publishes its sender with :func:`open_turn_sender` instead.
    """

    return _turn_sender_scope(sender)


turn_scoped(
    "turn_sender",
    variables=(_TURN_SENDER,),
    capture=lambda _agent: _TURN_SENDER.get(),
    bind=bind_turn_sender,
)


__all__ = [
    "bind_turn_sender",
    "current_turn_sender",
    "describe_turn_sender",
    "open_turn_sender",
    "turn_author",
    "turn_may_ask_the_sovereign",
]
