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

from .resolution import SenderResolution, api_key_sender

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
    "open_turn_sender",
    "turn_author",
]
