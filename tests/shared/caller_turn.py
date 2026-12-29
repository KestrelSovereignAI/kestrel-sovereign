"""Run a typed command in the turn its caller wrote.

A turn's entry point binds the turn's caller before any command runs, and a
command takes its caller's authority only when that caller wrote the turn
(rv-bridge-authority-1). A test that calls ``CommandHandler.handle`` directly
binds the caller the same way.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Awaitable, Iterator, Optional, TypeVar

from kestrel_sovereign.auth import CallerContext, caller_context_scope

T = TypeVar("T")


@contextmanager
def caller_turn(caller: Optional[CallerContext]) -> Iterator[None]:
    """Open the turn ``caller`` wrote, as an API turn's entry point does."""
    with caller_context_scope(caller):
        yield


async def in_turn(caller: Optional[CallerContext], awaitable: Awaitable[T]) -> T:
    """Await ``awaitable`` inside ``caller``'s own turn, for as long as it runs.

    A caller binding is revoked when its scope exits, so work started in a
    turn and awaited after it would run with no caller. Wrap the whole wait.
    """
    with caller_turn(caller):
        return await awaitable


async def handle_as(handler, user_input: str, caller: Optional[CallerContext]):
    """``handler.handle(user_input, caller=caller)`` inside ``caller``'s own turn."""
    with caller_turn(caller):
        return await handler.handle(user_input, caller=caller)
