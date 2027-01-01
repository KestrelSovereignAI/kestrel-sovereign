"""Shared LLM request-cancellation helpers."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import AsyncIterator, Awaitable, Callable, Optional, TypeVar
from kestrel_sovereign._async_ownership import OwnedOperation, await_owned_task
from kestrel_sovereign.execution_custody import bind_execution_cleanup, execution_terminal_error

CancelToken = Callable[[], bool]
AuthCancelFactory = Callable[[], BaseException]

_T = TypeVar("_T")
_POLL_INTERVAL_SECONDS = 0.1


class AuthCancellationToken:
    """Explicit cancellation token for interactive auth/login flows.

    This is intentionally separate from per-turn request cancellation:
    firing this token means the caller owns the abort signal and wants
    the auth layer to raise a typed, user-facing cancellation error.
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    async def wait(self) -> None:
        await self._event.wait()

    def raise_if_cancelled(self, exc_factory: AuthCancelFactory) -> None:
        if self.is_cancelled():
            raise exc_factory()


def raise_if_cancelled(cancel_token: Optional[CancelToken]) -> None:
    """Raise ``CancelledError`` when the request-bound token has fired."""
    if cancel_token is not None and cancel_token():
        raise asyncio.CancelledError


async def anext_or_cancelled(
    iterator: AsyncIterator[_T],
    cancel_token: Optional[CancelToken],
    *,
    poll_interval: float = _POLL_INTERVAL_SECONDS,
) -> _T:
    """Await the next async-iterator item while polling ``cancel_token``.

    ``async for`` only regains control after the provider yields an item. A
    silent SSE/WebSocket can therefore hide a user stop until an idle timeout.
    This helper keeps the provider ``__anext__`` task pending while polling the
    token, then cancels that pending read so the surrounding SDK stream context
    can close its underlying connection immediately.
    """
    raise_if_cancelled(cancel_token)
    task = asyncio.create_task(iterator.__anext__())
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=poll_interval)
            if done:
                return task.result()
            raise_if_cancelled(cancel_token)
    except BaseException as original:
        if not task.done():
            task.cancel()
        outcome = await await_owned_task(task)
        raise execution_terminal_error(original, outcome.error, outcome.cancellation)


async def await_or_cancelled(
    awaitable: Awaitable[_T],
    cancel_token: Optional[CancelToken],
    *,
    poll_interval: float = _POLL_INTERVAL_SECONDS,
    abandoned_result_cleanup: Callable[[_T], Awaitable[None] | None] | None = None,
) -> _T:
    """Await any operation while polling ``cancel_token``."""
    task = asyncio.ensure_future(awaitable)
    try:
        # Own even a pre-created coroutine when Stop was already requested;
        # it must be cancelled/joined, not abandoned unawaited at admission.
        raise_if_cancelled(cancel_token)
        while True:
            done, _ = await asyncio.wait({task}, timeout=poll_interval)
            if done:
                return task.result()
            raise_if_cancelled(cancel_token)
    except BaseException as original:
        if not task.done():
            task.cancel()
        outcome = await await_owned_task(task)
        if outcome.error is None and abandoned_result_cleanup is not None:
            try:
                operation = abandoned_result_cleanup(outcome.result)
                # A synchronous resource release (notably Lock.release) must
                # happen before any additional cleanup allocation can fail.
            except BaseException as cleanup_error:
                raise execution_terminal_error(
                    original, outcome.cancellation, cleanup_error, retain_originals=True,
                    isolate_control_originals=True,
                )
            if operation is None:
                raise execution_terminal_error(original, outcome.cancellation)
            with bind_execution_cleanup(None):
                cleanup = OwnedOperation(
                    operation, retirement_resource=outcome.result, retain_originals=True,
                )
            closed = await cleanup.observe()
            raise execution_terminal_error(
                original, outcome.cancellation, closed.error, closed.cancellation,
                retain_originals=True, isolate_control_originals=True,
            )
        raise execution_terminal_error(original, outcome.error, outcome.cancellation)


async def wait_event_or_cancelled(
    event: asyncio.Event,
    cancel_token: Optional[CancelToken],
    *,
    poll_interval: float = _POLL_INTERVAL_SECONDS,
) -> bool:
    """Wait for ``event``; return ``True`` if ``cancel_token`` fired first.

    Unlike :func:`await_or_cancelled` this raises nothing when the token
    fires. Work inside a side-effecting tool batch is never task-cancelled by
    Stop: the batch is joined to completion and Stop unwinds the turn after
    it (``_execute_tool_batch_at_stop_boundary``). A waiter there that must
    observe Stop -- a pending approval -- reads the turn's token instead and
    settles its own state, so it returns rather than raising a
    ``CancelledError`` nobody requested. Task cancellation and any enclosing
    ``asyncio.timeout`` still propagate unchanged.
    """
    if cancel_token is None:
        await event.wait()
        return False
    while not event.is_set():
        if cancel_token():
            return True
        try:
            async with asyncio.timeout(poll_interval):
                await event.wait()
        except TimeoutError:
            continue
    return False


async def await_or_auth_cancelled(
    awaitable: Awaitable[_T],
    cancellation_token: Optional[AuthCancellationToken],
    exc_factory: AuthCancelFactory,
) -> _T:
    """Await ``awaitable`` unless an explicit auth token fires first.

    Ordinary task cancellation is deliberately not translated here so
    outer ``asyncio.timeout(...)`` scopes can still rewrite their own
    ``CancelledError`` into ``TimeoutError``. Only the explicit auth
    token maps to the caller-provided typed exception.
    """
    if cancellation_token is None:
        return await awaitable
    task = asyncio.ensure_future(awaitable)
    abort_task = asyncio.create_task(cancellation_token.wait())
    try:
        cancellation_token.raise_if_cancelled(exc_factory)
        done, _ = await asyncio.wait(
            {task, abort_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if abort_task in done:
            if not task.done():
                task.cancel()
            outcome = await await_owned_task(task)
            raise execution_terminal_error(exc_factory(), outcome.error, outcome.cancellation)
        abort_task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await abort_task
        return task.result()
    except BaseException as original:
        if not task.done():
            task.cancel()
        outcome = await await_owned_task(task)
        if not abort_task.done():
            abort_task.cancel()
        abort_outcome = await await_owned_task(abort_task)
        raise execution_terminal_error(
            original, outcome.error, outcome.cancellation,
            abort_outcome.error, abort_outcome.cancellation,
        )


__all__ = [
    "AuthCancellationToken",
    "CancelToken",
    "anext_or_cancelled",
    "await_or_auth_cancelled",
    "await_or_cancelled",
    "raise_if_cancelled",
    "wait_event_or_cancelled",
]
